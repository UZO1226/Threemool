"""Compare gradual and abrupt release of the bounded recovery PI."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e369"))
from timed import pi

PROJECT = "e375_recovery_release"


def weight(elapsed, arm):
    if arm == "extended":
        return ((elapsed >= 0) & (elapsed < 9)).astype(float)
    assert arm == "gradual"
    return np.where(elapsed < 0, 0, np.clip((12 - elapsed) / 7, 0, 1))


def verify(trace, audit, starts, arm, timed, full):
    elapsed = np.arange(120)[None, :] - starts[:, None]
    gains = weight(elapsed, arm)
    prefix = elapsed < (9 if arm == "extended" else 6)
    np.testing.assert_array_equal(trace[prefix], full[prefix])
    np.testing.assert_array_equal(trace[elapsed < 6], timed[elapsed < 6])
    active = elapsed >= 0
    base, goal, candidate = audit[active].T
    change = np.clip(goal-base, -pi.LIMIT, pi.LIMIT)
    wanted = np.where(gains[active]==1, pi.limits(base,goal,"both"), base + gains[active]*change)
    accept = pi.inside(candidate-base, wanted-base)
    np.testing.assert_array_equal(trace[:,:,0][active], np.where(accept, candidate, base))
    back = active & (gains == 0)
    np.testing.assert_array_equal(trace[:,:,0][back], audit[:,:,0][back])
    assert np.isfinite(trace).all()


def run(root, seed):
    steps = np.arange(-1, 15)
    for arm in ("extended", "gradual"):
        g = weight(steps, arm)
        np.testing.assert_array_equal(g[(steps>=0)&(steps<6)], 1)
        np.testing.assert_allclose(g[(steps>=6)].sum(), 3, atol=1e-14)
        assert g[0] == g[-1] == 0
    study = pi.HistoricalStudy(seed, root / PROJECT)
    pi.calendar_windows(study, ("fit", "check"))
    with (study.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stage in ("fit", "check"):
            dates = study.dates[stage]
            for world in pi.WORLDS:
                cell = Path(f"s{seed}") / stage / world
                with np.load(root/"e369_timed_recovery"/cell/"timed.npz") as short, np.load(
                    root/"e363_recovery_only"/cell/"recovery.npz") as long:
                    day, members, codes = (short[k] for k in ("day", "member", "code"))
                    for k, v in (("day", day), ("member", members), ("code", codes)):
                        np.testing.assert_array_equal(v, long[k])
                    np.testing.assert_array_equal(day, np.repeat(dates, 5))
                    np.testing.assert_array_equal(members, np.tile(np.arange(5), len(dates)))
                    timed, full = short["trace"], long["trace"]
                starts = np.where(codes > 0, 6*((codes-1)//3) + 12, 120)
                for arm in ("gradual", "extended"):
                    dest = root / PROJECT / cell / (arm + ".npz")
                    if dest.exists():
                        with np.load(dest) as f:
                            for k, v in (("day",day), ("member",members), ("code",codes)):
                                np.testing.assert_array_equal(f[k],v)
                            trace, audit = f["trace"], f["audit"]
                    else:
                        trace, audit = pi.simulate(study, world, dates, codes, "both", initial_pulse=False,
                                                   recovery_weight=lambda t: weight(t-starts, arm))
                    verify(trace, audit, starts, arm, timed, full)
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        pi.publish(dest, day=day, member=members, code=codes, trace=trace, audit=audit)
                    print(seed, stage, world, arm, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10,15))
    args = p.parse_args()
    run(args.root, args.seed)
