"""Replay early and late reductions at full or half strength."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e344"))
import halves

PROJECT = "e354_half_cuts"
ARMS = ("early", "late", "both")


def scale_plan(original, codes, arm):
    age = np.arange(95) - (6 * ((codes - 1) // 3))[:, None]
    inside = (codes[:, None] > 0) & (age >= 0) & (age < 12)
    allowed = {"early": age < 6, "late": age >= 6, "both": inside}[arm]
    return np.where(inside & allowed & (original < 1000), (original + 1000) // 2, original)


def probe():
    codes = np.arange(43)
    original = np.stack([halves.factor(codes, t) for t in range(95)], axis=1)
    for arm in ARMS:
        expected = original.copy()
        for row, code in enumerate(codes[1:], 1):
            start = 6 * ((code - 1) // 3)
            for offset in range(12):
                eligible = arm == "both" or arm == ("early" if offset < 6 else "late")
                value = expected[row, start + offset]
                if eligible and value < 1000:
                    expected[row, start + offset] = 1000 - (1000 - value) // 2
        np.testing.assert_array_equal(expected, scale_plan(original, codes, arm))


def check_prefix(path, ref, plan, ref_plan):
    assert path.shape == ref.shape == (60, 120, 3) and np.isfinite(path).all()
    different = plan != ref_plan
    first = np.where(different.any(axis=1), different.argmax(axis=1), 120)
    unchanged = np.arange(120) < first[:, None]
    np.testing.assert_array_equal(path[unchanged], ref[unchanged])


def run(root, seed):
    probe()
    study = halves.HistoricalStudy(seed, root / PROJECT)
    halves.calendar_windows(study, halves.STAGES)
    with (study.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stage in halves.STAGES:
            dates = study.dates[stage]
            for world in halves.WORLDS:
                cell = Path(f"s{seed}") / stage / world
                source = root / "e325_overnight" / cell / "interleaved.npz"
                half = root / "e345_metered_pulse" / cell / "half_request.npz"
                with np.load(source) as f, np.load(half) as h:
                    day, member, codes = [f[k] for k in ("day", "member", "code")]
                    for k in ("day", "member", "code"):
                        np.testing.assert_array_equal(f[k], h[k])
                    np.testing.assert_array_equal(day, np.repeat(dates, 5))
                    np.testing.assert_array_equal(member, np.tile(np.arange(5), len(dates)))
                    original = f["scale"][:, :95]
                    np.testing.assert_array_equal(original, np.stack([halves.factor(codes, t) for t in range(95)], axis=1))
                    ref = np.stack([f[k] for k in halves.KEYS], axis=-1)
                    half_ref = h["trace"]
                folder = study.out / stage / world
                folder.mkdir(parents=True, exist_ok=True)
                for arm in ARMS:
                    dest = folder / (arm + ".npz")
                    plan = scale_plan(original, codes, arm)
                    if dest.exists():
                        with np.load(dest) as f:
                            for k, val in (("day", day), ("member", member), ("code", codes), ("scale", plan)):
                                np.testing.assert_array_equal(f[k], val)
                            path = f["trace"]
                    else:
                        path = halves.replay(study, world, dates, plan)
                    check_prefix(path, ref, plan, original)
                    check_prefix(path, half_ref, plan, (original + 1000) // 2)
                    if not dest.exists():
                        halves.publish(dest, day=day, member=member, code=codes, scale=plan, trace=path)
                    print(seed, stage, world, arm, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    run(args.root, args.seed)
