"""Check isolated water floors and integrate the paired post-correction supply rebound."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from signed import DT, HERE, METHODS, PROJECT, bounds, budget, dose


def physical(paths,end):
    air,nh,do=paths[:,:,:end].transpose(3,0,1,2)
    return np.stack((DT*air.sum(2),15*(nh>4).sum(2),15*(do>2).sum(2),nh.mean(2)),axis=-1)


def analyze(root,seed):
    metrics=pd.read_csv(root/PROJECT/f"s{seed}"/"metrics.csv").set_index(["stage","world","method","end"])
    floors,phases=[],[]
    names=(*budget.METHODS,*METHODS)
    for stage in ("fit","check"):
        for world in dose.pi.WORLDS:
            case=bounds.load(root,seed,stage,world,[(m,PROJECT) for m in METHODS])
            days,_,_,_,costs,paths,neutral=case
            _,_,codes,_,state,_,_=dose.program(root,f"s{seed}",stage,world)
            start=np.where(codes,15+6*((codes-1)//3),120)
            step=np.arange(120)[None,:]
            common=dict(seed=seed,stage=stage,world=world)
            for j,end in enumerate((95,120)):
                off=physical(neutral[None],end)[0]
                delta=physical(paths,end)-off
                for a,m in enumerate(names[4:],4):
                    avg=delta[a].mean(0)
                    saved=metrics.loc[stage,world,m,end]
                    np.testing.assert_allclose(np.r_[-100*avg[0]/off[:,0].mean(),avg],
                        saved[["saving","air","nh","do","mean_nh"]].to_numpy(float),rtol=0,atol=1e-8)
                # Optimize one physical water metric at a time, separately for each world.
                for i,m in ((1,"nh"),(2,"do"),(3,"mean_nh")):
                    low=delta[...,i].min(0)
                    np.testing.assert_allclose(low.mean(),costs[:,:,j,i].min(1).sum(),rtol=0,atol=1e-8)
                    for day in np.unique(days):
                        mask=(days==day)
                        floors.append(dict(**common,end=end,metric=m,day=day,day_floor=low[mask].mean(),
                                           period_floor=low.mean(),limit=.05 if i==3 else 0.))
            for left,right in (("shared","equal"),("absolute","equal_absolute"),("absolute","separate")):
                first,second=paths[[names.index(left),names.index(right)]]
                delta=DT*(first[:,:,0]-second[:,:,0])
                np.testing.assert_array_equal(delta[step<start[:,None]],0.)
                window=np.where((step>=start[:,None])&(step<start[:,None]+3),delta,0.).sum(1)
                after=np.where(step>=start[:,None]+3,delta,0.).sum(1)
                total=delta.sum(1)
                np.testing.assert_allclose(window+after,total,rtol=0,atol=1e-8)
                if left=="absolute" and right=="separate":
                    # Both policies first see exactly the same PI target and base supply.
                    with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}_{right}.npz") as f:
                        b=f["audit"][:,:,0]
                    diff=(first!=second).any(2)
                    for r in np.flatnonzero(diff.any(1)):
                        t=diff[r].argmax()
                        assert start[r]<t<start[r]+3
                        air,h,_=second[r,t-1]
                        nh=np.float32(h).item()
                        prev=np.float32(second[r,t-2,1]).item()
                        target=np.clip(air+4000*(nh-prev)+1600*(nh-3.2),0,9000)
                        prior=second[r,start[r]:t,0]-b[r,start[r]:t]
                        assert (prior*(target-b[r,t])<0).any()
                for day in np.unique(days):
                    q=(days==day)
                    phases.append(dict(**common,left=left,right=right,day=day,window=window[q].mean(),
                                       after=after[q].mean(),total=total[q].mean(),rows=int(q.sum()),
                                       supported=int((q&(state["neighbors"]>0)).sum()),
                                       positive_to_negative=int((q&(window>1e-8)&(total< -1e-8)).sum()),
                                       negative_to_positive=int((q&(window< -1e-8)&(total>1e-8)).sum())))
    print(seed,"both endpoints, water floors and post-window contributions verified",flush=True)
    return floors,phases


if __name__=="__main__":
    root=Path(sys.argv[1])
    seeds=list(map(int,sys.argv[2:])) or list(range(10,15))
    data=[analyze(root,seed) for seed in seeds]
    if len(sys.argv)==2:
        for name,tables in zip(("water_floors","phases"),zip(*data)):
            pd.DataFrame([record for table in tables for record in table]).to_csv(HERE/f"{name}.csv",index=False)

        prior=pd.read_csv(HERE.parent/"e330"/"six_conditions.csv")[["seed","world","prior_pct","prior_nh"]]
        assert len(prior)==6 and ((prior.prior_pct<0)&(prior.prior_nh>0)).all()
        outcomes=pd.concat([pd.read_csv(d/"metrics.csv") for d in (budget.HERE,HERE)])
        six=outcomes.query("stage=='fit' and end==120").merge(prior,on=["seed","world"],validate="many_to_one")
        six["recovered_air_nh"]=(six.saving>0)&(six.nh<=0)
        six.to_csv(HERE/"six_conditions.csv",index=False)
