"""Check full rotation coverage and the number of originally distinct early supplies."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def summarize(root):
    result = []
    for seed in range(10,15):
        directory = root/"e680_physical_action_branches"/f"s{seed}"
        full = pd.read_csv(directory/"validation.csv")
        assert len(full)==48 and (full.seed==seed).all()
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                source = pd.read_csv(directory/f"{stage}_{world}.csv")
                g = full.query("stage==@stage and world==@world").sort_values("k")
                pd.testing.assert_frame_equal(g.reset_index(drop=True),source.sort_values("k").reset_index(drop=True))
                np.testing.assert_array_equal(g.k,np.arange(12))
                assert (g.rows==60).all() and (g.batch==1).all()
                suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
                with np.load(root/"e416_four_flow_choices"/suffix) as f:
                    code,a = f["code"],f["actions"]
                with np.load(root/"e624_ranked_recovery_branches"/suffix) as f:
                    masks = f["masks"]
                with np.load(root/"e641_guarded_midpoint"/suffix) as f:
                    ends = f["ends"]
                active = code>0
                assert (g.active==active.sum()).all()
                first = masks[:,0]%2
                assert (masks%2==first[:,None]).all()
                distinct = active & (a[0,:,0]!=a[0,:,1])
                offered = (masks & 2) != 0
                both = offered.any(axis=1) & (~offered).any(axis=1)
                candidates = a[1+first, np.arange(len(code)), :2]
                low, high = candidates.T
                np.testing.assert_array_equal(ends[active,0], np.where(offered.all(axis=1),high,low)[active])
                np.testing.assert_array_equal(ends[active,1], np.where(offered.any(axis=1),high,low)[active])
                no_gap = low == high
                restricted = ~both & ~no_gap
                distinct45 = ends[:,0] != ends[:,1]
                assert ((no_gap.astype(int)+restricted+distinct45)[active] == 1).all()
                result.append(dict(seed=seed,stage=stage,world=world,rows=len(code),
                    active=active.sum(),traces=int(g.rows.sum()),active_traces=int(g.active.sum()),
                    distinct30=distinct.sum(),low30=(distinct&(first==0)).sum(),high30=(distinct&(first==1)).sum(),
                    distinct45=(active&distinct45).sum(),equal45=(active&no_gap).sum(),
                    restricted45=(active&restricted).sum()))
    records = pd.DataFrame(result)
    records.to_csv(HERE/"validation.csv",index=False)
    print(records.groupby("stage")[["traces","active_traces","distinct30","low30","high30","distinct45"]].sum().to_string())


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    summarize(p.parse_args().root)
