"""Reassess the first feasible direction with or without shared delivered-air credit."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e568 import signed

bounds,budget,dose=signed.bounds,signed.budget,signed.dose
PROJECT="e569_direction_air_budget"
METHODS=("opposite","opposite_budget")


def run(root,seed,pilot):
    folder=f"s{seed}"
    study=dose.pi.HistoricalStudy(seed,root/PROJECT)
    ref=pd.read_csv(HERE.parent/"e544"/"live.csv").query("seed==@seed").set_index(["stage","world","end"])
    old=pd.read_csv(signed.HERE/"bounds.csv").query("seed==@seed and methods==8").set_index(["stage","scope"])
    metrics,dates,limits,activity,floors=[],[],[],[],[]
    for stage in ("fit","check"):
        cases=[]
        for world in dose.pi.WORLDS:
            info=dose.program(root,folder,stage,world)
            days,members,code,initial,state,original,baseline=info
            start=np.where(code,15+6*((code-1)//3),120)
            support=state["neighbors"]>0
            rows=np.flatnonzero(support)
            slots=start[rows,None]+np.arange(3)
            with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
                np.testing.assert_array_equal(f["day"],days)
                np.testing.assert_array_equal(f["member"],members)
                neutral=np.stack([f[k] for k in ("air","nh4","max_do")],axis=2)
            with np.load(root/budget.PROJECT/folder/f"{stage}_{world}_shared.npz") as f:
                shared=f["trace"]
            traces=[baseline,shared]
            def select(which,picks,base,candidate):
                chosen=picks.copy()
                for i,r in enumerate(which):
                    direction=int(candidate[i]>base[i])
                    if (picks[i]>>1)&1 != direction:
                        label=dose.allowed_action(direction,(),int(state["parent"][r]),int(picks[i])%2,1)
                        if label>>1==direction:
                            chosen[i]=int(picks[i])^2
                return chosen
            for method,reference in zip(METHODS,(baseline,shared)):
                dest=study.out/f"{stage}_{world}_{method}.npz"
                if dest.exists():
                    with np.load(dest) as f:
                        for k,v in (("day",days),("member",members),("code",code)):
                            np.testing.assert_array_equal(f[k],v)
                        trace,audit,mask=f["trace"],f["audit"],f["mask"]
                else:
                    meter=budget.Budget("shared",start,support) if method=="opposite_budget" else None
                    mask,trace,audit,_=dose.simulate(study,stage,world,code,initial,state,original,"full",
                                                     constrain_goal=meter,select_direction=select)
                before=(np.arange(120)<start[:,None])|~support[:,None]
                np.testing.assert_array_equal(trace[before],reference[before])
                delta=trace[rows,start[rows],0]-baseline[rows,start[rows],0]
                np.testing.assert_array_equal(trace[rows[delta==0]],reference[rows[delta==0]])
                count=ref.loc[stage,world,120]
                assert (delta>0).sum()==count.new_raise and (delta<0).sum()==count.new_cut
                if method=="opposite":
                    with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as f:
                        np.testing.assert_array_equal(trace,f["paths"][mask,np.arange(len(days))])
                else:
                    np.testing.assert_array_equal(trace[rows,start[rows]],traces[-1][rows,start[rows]])
                    extra=budget.DT*np.maximum(0.,trace[rows[:,None],slots,0]-audit[rows[:,None],slots,0]).sum(1)
                    assert extra.max()<=budget.CAP+1e-8
                if not dest.exists():
                    dose.pi.publish(dest,day=days,member=members,code=code,mask=mask,trace=trace,audit=audit)
                traces.append(trace)
            key=dict(seed=seed,stage=stage,world=world)
            for d in np.unique(days):
                q=(days[rows]==d)
                activity.append(dict(**key,day=d,raises=int((delta[q]>0).sum()),cuts=int((delta[q]<0).sum())))
            for name,tr in zip(("full","shared",*METHODS),traces):
                result=budget.measures(tr,neutral,dict(**key,method=name))
                if name=="opposite":
                    for v in result:
                        cols=["saving","nh","do","mean_nh"]
                        np.testing.assert_allclose([v[k] for k in cols],ref.loc[(stage,world,v["end"]),cols].to_numpy(float),rtol=0,atol=1e-8)
                metrics.extend(result)
            for end in (95,120):
                flow=budget.physical(np.stack(traces)[:,:,:end])
                effects=(flow[2]-flow[0],flow[3]-flow[1])
                for d in np.unique(days):
                    for name,effect in zip(("unlimited","shared","interaction"),(*effects,effects[1]-effects[0])):
                        costs=effect[days==d].mean(0)
                        dates.append(dict(**key,day=d,end=end,effect=name,**dict(zip(("air","nh","do","mean_nh"),costs))))
            print(seed,stage,world,"direction and credit replay verified",flush=True)
            if pilot:
                return
            extra=[(m,signed.PROJECT) for m in signed.METHODS]+[(m,PROJECT) for m in METHODS]
            case=bounds.load(root,seed,stage,world,extra)
            cases.append(case)
            for k in (8,10):
                for j,end in enumerate((95,120)):
                    best=case[4][:,:k,j,1:].min(1)*len(days)
                    for day in np.unique(days):
                        floors.append(dict(**key,options=k,end=end,day=day,
                            **dict(zip(("nh","do","mean_nh"),best[days==day].mean(0)))))
        for name,ids in (("factorial",[0,3,8,9]),("eight",range(8)),("ten",range(10))):
            arms=np.broadcast_to(np.array(ids)[:,None],(len(ids),len(cases[0][0])))
            for scope,value in zip(("shared","independent"),bounds.components.bound(cases,[arms,arms])):
                refrow=old.loc[stage,scope]
                prior=refrow.saving if refrow.water else -np.inf
                if name=="eight":
                    np.testing.assert_allclose(value,prior,atol=2e-7,rtol=0)
                if name=="ten":
                    assert value>=prior-2e-7
                limits.append(dict(seed=seed,stage=stage,scope=scope,family=name,water=np.isfinite(value),
                              half=value>=.5-1e-8,saving=value if np.isfinite(value) else np.nan))
    for name,data in (("metrics",metrics),("factorial",dates),("bounds",limits),("floors",floors),("activity",activity)):
        pd.DataFrame(data).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","factorial","bounds","floors","activity"):
            df=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            df.to_csv(HERE/f"{name}.csv",index=False)
