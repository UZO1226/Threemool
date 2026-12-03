"""Integrate isolated pulses directly from the two archived traces at each frozen decision."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def run(root):
    pairs=pd.read_csv(HERE/"pairs.csv")
    for (seed,stage,world),group in pairs.groupby(["seed","stage","world"]):
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            day,member,code,paths=(f[k] for k in ("day","member","code","paths"))
        index={(d,m):r for r,(d,m) in enumerate(zip(day,member))}
        for v in group.itertuples():
            r=index[v.day,v.member]
            t=15+6*((code[r]-1)//3)+v.slot-1
            a,b=paths[[v.pulse_mask,v.base_mask],r]
            np.testing.assert_array_equal(a[:t],b[:t])
            def cost(tr):
                flow,nh,do=tr[t:t+v.h].T
                return np.array([.25*flow.sum(),15*(nh>4).sum(),15*(do>2).sum(),nh.mean()])
            np.testing.assert_allclose(cost(a)-cost(b),[v.air,v.nh,v.do,v.mean_nh],atol=1e-8,rtol=0)
    pivot=pairs.pivot(index=["stage","seed","world","day","member","slot"],columns="h",values="air")
    rows=[]
    for stage,df in pivot.groupby(level="stage"):
        for h in (1,4,12):
            rows.append(dict(stage=stage,h=h,n=len(df),sign_hits=(np.sign(df[h])==np.sign(df[120])).sum(),
                             delayed_mae_m3=(df[h]-df[120]).abs().mean()))
    pd.DataFrame(rows).to_csv(HERE/"agreement.csv",index=False)
    print(len(pairs),"paired integrals verified")


if __name__=="__main__":
    run(Path(sys.argv[1]))
