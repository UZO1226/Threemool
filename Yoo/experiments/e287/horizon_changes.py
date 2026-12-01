"""Count matched candidate decisions that change when delayed physical costs are included."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from day_costs import PREFIXES, PROJECT, STARTS, WORLDS, daily_labels


def compare(short, end, volume, step):
    s_ok, s_weights = daily_labels(short,volume)
    d_ok, d_weights = daily_labels(end,volume)
    local = s_weights.argmax(axis=1)
    terminal = d_weights.argmax(axis=1)
    rows = np.arange(len(step))
    delta = end[rows,local] - end[:,0]
    proposed = local != 0
    failed = proposed & ~d_ok[rows,local]
    reasons = np.column_stack([delta[:,0]>=0,delta[:,1]>0,delta[:,2]>0,delta[:,3]/95>.05])
    np.testing.assert_array_equal(proposed & reasons.any(axis=1),failed)
    last = step == STARTS[-1]
    np.testing.assert_array_equal(short[last],end[last])
    np.testing.assert_array_equal(local[last],terminal[last])
    return dict(states=len(step), nonneutral_candidate_pairs=len(step)*3,
                short_eligible_pairs=s_ok[:,1:].sum(), day_eligible_pairs=d_ok[:,1:].sum(),
                lost_eligible_pairs=(s_ok[:,1:] & ~d_ok[:,1:]).sum(),
                gained_eligible_pairs=(d_ok[:,1:] & ~s_ok[:,1:]).sum(),
                best_profile_changes=(local != terminal).sum(),
                short_best_nonneutral=proposed.sum(), short_best_fails_day=failed.sum(),
                short_best_loses_air=(proposed & reasons[:,0]).sum(),
                short_best_worse_nh_time=(proposed & reasons[:,1]).sum(),
                short_best_worse_do_time=(proposed & reasons[:,2]).sum(),
                short_best_worse_mean_nh=(proposed & reasons[:,3]).sum())


def audit(root, seed, prefix, world):
    with np.load(root/PROJECT/f"s{seed}"/f"training_{world}_{prefix}.npz") as f:
        assert len(f["step"]) == 420
        return dict(seed=seed,prefix=prefix,world=world,**compare(f["short"],f["day_cost"],f["volume"],f["step"]))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--prefix",choices=PREFIXES)
    p.add_argument("--world",choices=WORLDS)
    a=p.parse_args()
    rows=[audit(a.root,a.seed,prefix,world) for prefix in ([a.prefix] if a.prefix else PREFIXES)
          for world in ([a.world] if a.world else WORLDS)]
    print(pd.DataFrame(rows).to_csv(index=False),end="")
