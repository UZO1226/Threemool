"""Summarize stored sensor discrepancies and actor responses without rerunning a policy."""
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = Path("/home/jio/fcsrl_src/results")
sensors, periods = [], []
for world in ("v11","past148"):
    with np.load(root/f"e1212/{world}_observations.npz") as z:
        sim, real = z["sim"].astype(float), z["real"].astype(float)
    for col,name in zip([0,11,12,1,2,3,4],["nh4","delta15","delta60","no3","do1","do2","do3"]):
        scale = real[...,col].std()
        err = np.abs(sim[...,col]-real[...,col])
        sensors.append([world,name,err.mean(),scale,err.mean()/scale])
    with np.load(root/f"e1210/{world}_0.npz") as z:
        print(world,"recorded air",z["values"][-1,:,:,0].mean())
    commands = np.stack([np.load(root/f"e1212/{world}_{i}.npz")["commands"] for i in range(8)])
    diff = commands[:,:,0]-commands[:,:,3]
    denom = np.abs(diff[1,0]).mean()
    print("mean NH4 (sim, real)",sim[...,0].mean(),real[...,0].mean())
    print("mean real-input proposal",commands[:,:,3].mean((0,2,3)))
    print("MAE, bias",np.abs(diff).mean((0,2,3)),diff.mean((0,2,3)))
    print("seed 1 NH4 swap fraction",np.abs(commands[1,0,1]-commands[1,0,3]).mean()/denom)
    for k in range(4):
        ix = slice(24*k,24*(k+1))
        periods.append([world,k,np.abs(sim[:,ix,0]-real[:,ix,0]).mean(),np.abs(diff[:,0,:,ix]).mean()])
for data,name,cols in [(sensors,"review_sensors","world sensor mae measured_sd normalized_mae"),(periods,"review_periods","world part nh4_mae proposal_mae")]:
    df = pd.DataFrame(data,columns=cols.split())
    df.to_csv(here/f"{name}.csv",index=False)
    print(df.round(3).to_string(index=False))
