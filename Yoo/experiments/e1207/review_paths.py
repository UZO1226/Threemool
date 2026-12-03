"""Separate native differences from the change induced by proportional rescaling."""
from pathlib import Path
import numpy as np
ROOT=Path("/home/jio/fcsrl_src/results/e1207")
for world in ("v11","past148"):
    rows=[]
    for seed in range(8):
        with np.load(ROOT/f"{world}_{seed}.npz") as z:
            arr=z["values"]
        air=arr[:2,:,:,0].sum(-1)
        nh=15*(arr[:4,:,:,1]>4).sum(-1)
        assert not np.any(air[0]==air[1])
        shrink=air[0]>air[1]
        ratio=air.min(0)/air.max(0)
        rows.append(np.column_stack([shrink,ratio,nh[0]-nh[1],nh[2]-nh[3]]))
        print(world,seed,"shrink full / matched NH",shrink.mean(),(nh[2]-nh[3]).mean())
    group,ratio,native,matched=np.concatenate(rows).T
    print(world,"count full reduced",group.sum(),len(group),"ratio min/median/below .8",ratio.min(),np.median(ratio),(ratio<.8).mean())
    for lo,hi in ((0,1),(0,.8),(.8,.95),(.95,1)):
        for full in (True,False):
            ix=(group==full)&(ratio>=lo)&(ratio<hi)
            print(world,lo,hi,full,"count, native, matched, change",ix.sum(),*[round(x[ix].mean(),2) for x in (native,matched,matched-native)])
