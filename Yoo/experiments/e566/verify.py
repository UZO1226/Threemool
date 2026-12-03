"""Reconstruct sensor commands, metered volumes and both endpoints from stored paths."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from budget import CAP, DT, HERE, METHODS, PROJECT, dose


def measure(path,end):
    air,nh,oxygen=path[:,:end].transpose(2,0,1)
    return np.column_stack((air.sum(1)/4., (nh>4).sum(1)*15, (oxygen>2).sum(1)*15, nh.mean(1)))


def check_cell(root,seed,stage,world,metrics):
    folder=f"s{seed}"
    days,members,code,_,state,original,baseline=dose.program(root,folder,stage,world)
    rows=np.flatnonzero(state["neighbors"]>0)
    slots=15+6*((code[rows]-1)//3)
    with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
        off=np.stack([f[k] for k in ("air","nh4","max_do")],axis=2)
    counts=[]
    for method in METHODS:
        project=dose.PROJECT if method=="full" else PROJECT
        with np.load(root/project/folder/f"{stage}_{world}_{method}.npz") as f:
            path,audit=f["trace"],f["audit"]
        left=np.full(len(rows),CAP)
        picks=state["at45"][rows].copy()
        for j in range(3):
            t=slots+j
            prev=path[rows,t-1]
            prev2=path[rows,t-2]
            h,o=prev[:,1:].astype(np.float32).astype(float).T
            h0,o0=prev2[:,1:].astype(np.float32).astype(float).T
            base,goal,candidate=audit[rows,t].T
            request=np.clip(prev[:,0]+4000*(h-h0)+1600*(h-3.2),0,9000)
            cap={"full":np.inf,"shared":np.maximum(left,0),"zero":0.,"equal":CAP/3}[method]
            np.testing.assert_allclose(goal,np.minimum(request,base+cap/DT),atol=1e-8,rtol=0)
            if j:
                for i,r in enumerate(rows):
                    sign=(h[i]-h0[i],o0[i]-o[i],prev2[i,0]-prev[i,0])
                    rule=state["rule60" if j==1 else "rule75"][r]
                    picks[i]=dose.allowed_action(int(rule),sign,int(state["parent"][r]),int(picks[i])%(1<<(j+1)),j+1)
            high=(picks & (1<<(j+1)))!=0
            change=candidate-base
            wanted=np.clip(goal-base,-450,450)
            use=(change*wanted>0)&(abs(change)<=abs((base+wanted)-base))&np.where(high,change>0,change<0)
            np.testing.assert_array_equal(path[rows,t,0],np.where(use,candidate,base))
            left-=DT*np.maximum(0,path[rows,t,0]-base)
        different=(path!=baseline).any(axis=(1,2))
        for end in (95,120):
            zero=measure(off,end)
            delta=(measure(path,end)-zero).mean(0)
            saving=-100*delta[0]/zero[:,0].mean()
            rec=metrics.loc[(stage,world,method,end)]
            np.testing.assert_allclose(np.r_[saving,delta],rec[["saving","air","nh","do","mean_nh"]].to_numpy(float),rtol=0,atol=1e-8)
        counts.append(dict(seed=seed,stage=stage,world=world,method=method,changed=int(different.sum()),
                           changed_dates=len(np.unique(days[different])),eligible_dates=len(np.unique(days[rows]))))
    return counts


if __name__=="__main__":
    root=Path(sys.argv[1])
    records=[]
    seeds=list(map(int,sys.argv[2:])) or list(range(10,15))
    for seed in seeds:
        metrics=pd.read_csv(root/PROJECT/f"s{seed}"/"metrics.csv").set_index(["stage","world","method","end"])
        for stage in ("fit","check"):
            for world in dose.pi.WORLDS:
                records.extend(check_cell(root,seed,stage,world,metrics))
        print(seed,"all reconstructed commands and integrals agree",flush=True)
    if len(sys.argv)==2:
        pd.DataFrame(records).to_csv(HERE/"activity.csv",index=False)
