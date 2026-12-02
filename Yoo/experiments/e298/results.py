"""Verify period metrics from every 15-minute trajectory and count joint actor-seed successes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_days import METHODS, PROJECT, STAGES, WORLDS, save_complete
from verify_physical import physical


def summarize(root, stages, *, project=PROJECT, methods=METHODS):
    rows = []
    for stage in stages:
        for seed in range(10,15):
            prefix = Path(f"s{seed}")
            table = pd.read_csv(root/project/prefix/f"metrics_{stage}.csv")
            actual = table.set_index(["method","world"],verify_integrity=True).sort_index()
            expected = pd.MultiIndex.from_product([sorted(methods), sorted(WORLDS)],names=actual.index.names)
            pd.testing.assert_index_equal(actual.index,expected)
            assert (table.seed==seed).all() and (table.stage==stage).all()
            for world in WORLDS:
                cell = prefix/stage/world
                days,base = physical(root/"e281_flow_memory"/cell/"baseline.npz",stage)
                for method in methods:
                    other,operated = physical(root/project/cell/f"{method}.npz",stage)
                    pd.testing.assert_index_equal(days,other)
                    change = operated-base
                    saving = 100*(1-operated[0]/base[0])
                    row = actual.loc[(method,world)]
                    np.testing.assert_allclose([*change,saving],row[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),
                                               rtol=0,atol=1e-9)
                    air = saving>=.5 if stage in ("early","late") else saving>0
                    assert isinstance(row.strong,(bool,np.bool_))
                    assert row.strong == (air and (change[1:] <= [0,0,.05]).all())
            rows.append(table)
    metrics = pd.concat(rows,ignore_index=True)
    flags = metrics.groupby(["method","seed","stage"]).strong.all().unstack("stage").loc[:,list(stages)]
    flags["all_periods"] = flags.all(axis=1)
    counts = flags.groupby(level="method").sum()
    counts["joint_seeds"] = [" ".join(str(s) for s in range(10,15) if flags.loc[(method,s),"all_periods"])
                             for method in counts.index]
    return metrics, counts.reset_index()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--historical",action="store_true")
    a=p.parse_args()
    stages=("fit","check") if a.historical else STAGES
    metrics,verdict=summarize(a.root,stages)
    prefix="historical_" if a.historical else ""
    save_complete(metrics,a.root/PROJECT/f"{prefix}metrics.csv")
    save_complete(verdict,a.root/PROJECT/f"{prefix}verdict.csv")
    print(verdict.to_string(index=False),flush=True)
