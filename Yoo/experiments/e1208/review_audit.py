"""Check the review from raw episode outputs and historical records."""
import numpy as np
from budget import allowed_days,old

root=old.root
days=allowed_days()
_,records=old.load_development(None)
observed=np.array([records[d]["air"][:95] for d in days])
print("record total raw / bounded",observed.sum(1).mean()/4,observed.clip(0,9000).sum(1).mean()/4)
for world in ("v11","past148"):
    differences=[]
    diagnostics=[]
    for seed in range(8):
        with np.load(root/f"e1208/{world}_{seed}.npz") as z:
            values=z["values"]
        air,nh,do,proposed=values[2:].transpose(3,0,1,2)
        differences.append(15*np.diff((nh>4).sum(-1).mean(1))[0]*-1)
        per_seed=[]
        for arm,policy in enumerate(("full","frozen")):
            with np.load(root/f"e174/main/{policy}/seed_{seed}/{world}_off.npz") as src:
                keep=np.isin(src["day"],days)
                free_air=src["air"][keep].sum(-1).mean()/4
                free_n=15*(src["nh4"][keep]>4).sum(-1).mean()
                free_d=15*(src["do"][keep]>2).sum(-1).mean()
            difference=air[arm]-proposed[arm]
            # Compare complete 4-step blocks only for the phase summary.
            phase=air[arm,:,:92].reshape(-1,4).mean(0)
            per_seed.append([free_air,free_n,free_d,proposed[arm].sum(-1).mean()/4,
                             (difference>1e-6).mean(),(difference< -1e-6).mean(),*phase])
        diagnostics.append(per_seed)
    print(world,"NH4 differences",np.round(differences,2))
    print("native air,NH4,DO / proposal / up,down / four phases",np.round(np.mean(diagnostics,axis=0),3))
