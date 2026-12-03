"""Verify donor exclusions, same-clock matches and measured effects from raw trajectories."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def check(root):
    df = pd.read_csv(HERE/"effects.csv")
    assert len(df)==5880
    for seed in range(10,15):
        donors=pd.read_csv(root/"e576_clock_transfer"/f"s{seed}"/"donors.csv")
        for (stage,world),g in df[df.seed==seed].groupby(["stage","world"]):
            key=f"{stage}_{world}.npz"
            with np.load(root/"e570_accept_decline"/f"s{seed}"/key) as f:
                days,member,menu=f["day"],f["member"],f["routes"]
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/key) as f:
                trace=f["paths"]
            dates=days.astype("datetime64[D]")
            blocked=np.unique(np.r_[dates,dates-1,dates+1])
            q=donors[(donors.stage==stage)&(donors.world==world)]
            d=q.source_day.to_numpy(dtype="datetime64[D]")
            assert not np.isin(d,blocked).any() and (d+1<q.day.to_numpy(dtype="datetime64[D]")).all()
            same=q[q.method=="clock"]
            assert (same.step==same.source_step).all()
            assert not q.duplicated(["method","day","member","source_world","source_day"]).any()
            n=q.groupby(["day","member","source_world","method"]).size().unstack(fill_value=0)
            np.testing.assert_array_equal(n.get("count",0), n.get("clock",0))
            for end in (95,120):
                def measures(p):
                    a,h,o=np.moveaxis(trace[menu[p],np.arange(len(days)),:end],-1,0)
                    return np.column_stack((.25*a.sum(1),15*(h>4).sum(1),15*(o>2).sum(1),h.mean(1)))
                truth=measures(18)-measures(13)
                target=pd.DataFrame(truth,index=pd.MultiIndex.from_arrays([days,member]))
                gg=g[g.end==end]
                actual=target.loc[list(zip(gg.day,gg.member))].to_numpy()
                np.testing.assert_allclose(actual,gg[["air","nh","do","mean_nh"]].to_numpy(),rtol=0,atol=1e-8)
    print("All donor dates, matched counts, timestamps and paired endpoints verified.")


if __name__=="__main__":
    check(Path(sys.argv[1]))
