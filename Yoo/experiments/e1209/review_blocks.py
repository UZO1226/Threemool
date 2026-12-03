"""Compare archived unconstrained actions with the hourly profile on eligible days."""
from pathlib import Path
import numpy as np
import pandas as pd
from ceiling import HERE,old,allowed_days

rows=[]
for world in ("v11","past148"):
    blocks=[]
    for seed in range(8):
        with np.load(old.root/f"e174/main/full/seed_{seed}/{world}_off.npz") as src, np.load(old.root/f"e1209/{world}_{seed}.npz") as out:
            take=np.isin(src["day"],allowed_days())
            air=src["air"][take]
            np.testing.assert_equal(src["day"][take],np.repeat(allowed_days(),5))
            q=.99*out["quotas"]
            blocks.append(np.stack([air[:,k:k+4].sum(1)/4 for k in range(0,95,4)],axis=1))
    block=np.concatenate(blocks)
    over=block-q
    share=(over>1e-6).mean(0)
    print(world,"exceed fraction, excess m3", (over>1e-6).mean(),np.maximum(over,0).sum(1).mean())
    print("max mean / max exceed / smallest 4 full-hour caps",block.mean(0).argmax(),share.argmax(),q[:23].argsort()[:4])
    for j in range(24):
        rows.append([world,j,q[j],block[:,j].mean(),share[j],np.maximum(over[:,j],0).mean()])
frame=pd.DataFrame(rows,columns="world block cap_m3 free_mean_m3 exceed_fraction mean_excess_m3".split())
frame.to_csv(HERE/"review_blocks.csv",index=False)
print(frame.query("block in [11,12,13]").round(3).to_string(index=False))
