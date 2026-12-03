"""Change the magnitude of guarded PI corrections while holding the learned schedule fixed."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e416"))
import branches

pi = branches.pi
PROJECT = "e475_directional_pi_magnitude"
DOSE = {"full": (1., 1.), "half_cut": (.5, 1.), "half_raise": (1., .5), "half_both": (.5, .5)}


def simulate(study, stage, world, code, mask, gains):
    start = np.where(code > 0, 12 + 6*((code-1)//3), 120)
    def settings(t):
        slot = t-start-2
        high = (mask & (1 << np.clip(slot, 0, 3))) != 0
        window = (slot >= 0) & (slot < 4)
        return window, high

    def weight(t):
        window, high = settings(t)
        return np.where(window, np.where(high, gains[1], gains[0]), 1.)

    def choose(t, obs, log, base, goal, proposal, accepted):
        window, high = settings(t)
        return ((t == start) & (proposal < base)) | (window & np.where(high, proposal > base, proposal < base))

    return pi.simulate(study, world, study.dates[stage], code, "both", initial_pulse=False,
                       recovery_switch=choose, recovery_weight=weight)


def run(root, seed, smoke):
    from audit import inspect
    study = pi.HistoricalStudy(seed, root/PROJECT)
    for stage in ("fit", "check"):
        for world in pi.WORLDS:
            name = f"{stage}_{world}"
            with np.load(root/"e473_daily_inflow_policy"/f"s{seed}"/f"{name}_change.npz") as policy, np.load(
                    root/"e416_four_flow_choices"/f"s{seed}"/(name+".npz")) as tree:
                day, member, code = (tree[k] for k in ("day", "member", "code"))
                for k in ("day","member"):
                    np.testing.assert_array_equal(tree[k],policy[k])
                mask, original = policy["mask"], policy["trace"]
                np.testing.assert_array_equal(original,tree["paths"][mask,np.arange(len(day))])
            for method, gains in DOSE.items():
                dest = study.out/f"{name}_{method}.npz"
                if dest.exists():
                    with np.load(dest) as saved:
                        trace, audit = saved["trace"], saved["audit"]
                        for k, v in (("day",day),("member",member),("code",code),("mask",mask)):
                            np.testing.assert_array_equal(saved[k],v)
                else:
                    trace, audit = simulate(study,stage,world,code,mask,gains)
                inspect(trace,audit,original,code,mask,gains)
                if not smoke and not dest.exists():
                    pi.publish(dest,day=day,member=member,code=code,mask=mask,trace=trace,audit=audit)
            print(seed,stage,world,"all four magnitudes verified",flush=True)
            if smoke:
                return


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.seed is None:
        from audit import report
        report(args.root)
    else:
        run(args.root,args.seed,args.smoke)
