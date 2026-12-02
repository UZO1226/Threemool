"""Tabulate e293–295 against every registered comparator after their physical evaluations."""
import argparse
from contextlib import redirect_stdout
from pathlib import Path
import sys

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/"e283"))
from verify_physical import verify

EXPERIMENTS = {
    "e293_initial_state_scenarios": ("current_start", ("donor_start","archived_cost")),
    "e294_paired_change": ("paired_change", ("current_start","archived_cost")),
    "e295_three_hour_inflow": ("updated_inflow", ("opening_inflow","uniform_late")),
}
STAGES = ("fit","check","early","late")
METRICS = ["air","nh","do","mean_nh4","saving_pct","strong"]


def tabulate(tables, stages, seeds):
    index = pd.MultiIndex.from_product([seeds,sorted(stages),["raw","refit"]],names=["seed","stage","world"])
    methods = {}
    rows = []
    for folder,(primary,comparators) in EXPERIMENTS.items():
        metrics = tables[folder]
        assert set((primary,*comparators)).issubset(metrics.method)
        for method,table in metrics.groupby("method"):
            m = table.set_index(index.names)[METRICS].sort_index()
            pd.testing.assert_index_equal(m.index,index)
            minimum = np.where(index.get_level_values("stage").isin(["early","late"]),.5,0)
            expected = np.where(minimum>0,m.saving_pct>=minimum,m.saving_pct>0)
            expected &= (m.nh<=0) & (m["do"]<=0) & (m.mean_nh4<=.05)
            np.testing.assert_array_equal(m.strong,expected)
            if method in methods:
                pd.testing.assert_frame_equal(m,methods[method],rtol=0,atol=1e-10)
            methods[method] = m
        for method in (primary,*comparators,*sorted(set(metrics.method)-{primary,*comparators})):
            m = methods[method]
            for stage in stages:
                good = m.xs(stage,level="stage").strong
                joint = good.groupby(level="seed").all()
                rows.append(dict(experiment=folder[:4],method=method,stage=stage,
                                 passing_worlds=int(good.sum()),joint_count=int(joint.sum()),
                                 joint_seeds=" ".join(map(str,joint[joint].index))))
            if tuple(stages)==STAGES:
                joint = m.strong.groupby(level="seed").all()
                rows.append(dict(experiment=folder[:4],method=method,stage="all",passing_worlds=int(m.strong.sum()),
                                 joint_count=int(joint.sum()),joint_seeds=" ".join(map(str,joint[joint].index))))
    return pd.DataFrame(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    seeds=list(range(10,15))
    with redirect_stdout(sys.stderr):
        verify(a.root,seeds,tuple(name[:4] for name in EXPERIMENTS))
    tables={name:pd.read_csv(a.root/name/"metrics.csv") for name in EXPERIMENTS}
    summary=tabulate(tables,STAGES,seeds)
    for name,(primary,controls) in EXPERIMENTS.items():
        verdict=pd.read_csv(a.root/name/"verdict.csv")
        for method in verdict.method.unique():
            counted=verdict[verdict.method==method].admitted_strong.sum()
            row=summary[(summary.experiment==name[:4])&(summary.method==method)&(summary.stage=="all")]
            assert counted==row.joint_count.item()
    print(summary.to_csv(index=False),end="")
