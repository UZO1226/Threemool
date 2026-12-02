"""Reconcile the seven distinct e293–295 methods with a completed period's physical traces."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from score_update import PARENT, SOURCES, STAGES, WORLDS
from profile_results import stage_results
from verify_physical import physical


def collect(root, stage, seeds):
    sources = dict(SOURCES, paired_change="e294_paired_change", donor_start=PARENT, archived_cost=PARENT)
    rows = []
    for seed in seeds:
        for world in WORLDS:
            relative = Path(f"s{seed}")/stage/world
            metrics,_ = stage_results(root,seed,stage,world,sources)
            keys,base = physical(root/"e281_flow_memory"/relative/"baseline.npz",stage)
            for row in metrics:
                method = row["method"]
                other,operated = physical(root/sources[method]/relative/f"{method}.npz",stage)
                pd.testing.assert_index_equal(keys,other)
                change = operated-base
                saving = 100*(1-operated[0]/base[0])
                np.testing.assert_allclose([*change,saving],[row[k] for k in ("air","nh","do","mean_nh4","saving_pct")],
                                           rtol=0,atol=1e-9)
                air_ok = saving>=.5 if stage in ("early","late") else saving>0.
                assert (air_ok and (change[1:]<=[0.,0.,.05]).all())==row["strong"]
                rows.append({k:row[k] for k in ("seed","stage","world","method","air","nh","do","mean_nh4","saving_pct","strong")})
    table = pd.DataFrame(rows)
    assert len(table)==len(seeds)*2*7 and not table.duplicated(["seed","world","method"]).any()
    return table


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=STAGES)
    p.add_argument("seeds",nargs="+",type=int,choices=range(10,15))
    a=p.parse_args()
    print(collect(a.root,a.stage,a.seeds).to_csv(index=False),end="")
