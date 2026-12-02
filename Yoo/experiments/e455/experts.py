"""Measure the capacity of selecting among forecast-based process experts."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e453"))
import components as prior
sys.path.insert(0,str(HERE.parent/"e396"))
from exceptions import minimum

stable,direct,planner,model,effect=prior.stable,prior.direct,prior.planner,prior.model,prior.effect
PROJECT="e455_process_expert_capacity"


def proposals(root,seed,stage,w,banks,water):
    case=planner.prior.load(root,seed,stage,w)
    cell=stable.load(root,seed,stage,w)
    days=cell.day.astype("datetime64[D]")
    blocked=np.unique(np.r_[days-1,days,days+1])
    eligible={d:[np.flatnonzero((b.day+1<d)&~np.isin(b.day,blocked)) for b in banks] for d in np.unique(days)}
    ids=np.zeros((len(days),3),int)
    for r in np.flatnonzero(case.code):
        keep=eligible[days[r]]
        if not all(len(k) for k in keep):
            continue
        obs=water.loc[stage,w,case.day[r],case.member[r]]
        pred=obs[["projected_nh","projected_do"]].to_numpy()
        x=cell.inputs[r]
        step=14+6*((case.code[r]-1)//3)
        flow=case.actions[0,r,:2]
        np.testing.assert_array_equal(flow,obs.flow.to_numpy())
        assert (obs.step==step).all()
        q=np.column_stack((np.broadcast_to(x,(2,6)),[step,step],flow,pred-x[3:5]))
        cost=model.immediate(flow,pred)
        f=[effect.estimate(b,k,q,cost,"anchored") for b,k in zip(banks,keep)]
        ids[r]=[prior.choose(f),prior.choose([f[0]]),prior.choose([f[1]])]
    with np.load(root/effect.PROJECT/f"s{seed}"/f"{stage}_{w}_anchored.npz") as old:
        np.testing.assert_array_equal(ids[:,0],old["mask"])
        np.testing.assert_array_equal(case.paths[ids[:,0],np.arange(len(days))],old["trace"])
    n=len(days)
    rows=np.arange(n)
    differs=(case.paths[ids[:,1],rows]!=case.paths[ids[:,2],rows]).any(axis=(1,2))
    delta=cell.delta[rows[:,None],np.searchsorted(stable.MASKS,ids)]
    cost=delta.copy()
    cost[...,0]*=100/cell.air_base
    return cell,ids,delta,cost/n,int(differs.sum())


def run(root,seed,smoke):
    banks=[model.build(planner.expanded.load(root,seed,w)) for w in stable.WORLDS]
    water=pd.read_csv(root/model.PROJECT/f"s{seed}"/"water.csv",float_precision="round_trip").set_index(
        ["stage","world","day","member","bit"]).sort_index()
    bounds,metrics,routes,activity=[],[],[],[]
    for stage in stable.STAGES:
        data=[proposals(root,seed,stage,w,banks,water) for w in stable.WORLDS]
        n=len(data[0][0].day)
        for w,(cell,ids,_,_,changed) in zip(stable.WORLDS,data):
            np.testing.assert_array_equal(cell.day,data[0][0].day)
            np.testing.assert_array_equal(cell.member,data[0][0].member)
            activity.append(dict(seed=seed,stage=stage,world=w,distinct_masks=(ids[:,1]!=ids[:,2]).sum(),distinct_paths=changed))
        for boundary in ("carry","all"):
            view=slice(None) if boundary=="all" else slice(2)
            costs=[x[3][:,:,view] for x in data]
            arms={name:[np.full(n,i),np.full(n,i)] for i,name in enumerate(("joint","raw","refit"))}
            arms["known_source"]=[np.ones(n,int),np.full(n,2)]
            for menu,indices in (("two",np.array([1,2])),("three",np.arange(3))):
                subsets=[cost[:,indices] for cost in costs]
                shared=minimum(np.concatenate(subsets,axis=2))
                arms[menu+"_paired"]=None if shared is None else [indices[shared]]*2
                free=[minimum(s) for s in subsets] if shared is None else [shared]*2
                arms[menu+"_free"]=None if any(s is None for s in free) else [indices[s] for s in free]
            flags={}
            for mode,options in arms.items():
                tag=dict(seed=seed,stage=stage,boundary=boundary,mode=mode)
                feasible=options is not None
                if feasible:
                    for w,(cell,ids,delta,_,_),pick in zip(stable.WORLDS,data,options):
                        d=delta[np.arange(n),pick].mean(0)
                        saving=-100*d[:,0]/cell.air_base
                        safe=(d[:,1:]<=stable.LIMIT[1:]+1e-8).all(1)
                        ok=safe&(saving>=.5-1e-8)
                        feasible &= ok[view].all()
                        for j,end in enumerate(stable.CONDITIONS):
                            metrics.append(dict(**tag,world=w,endpoint=end,saving_pct=saving[j],half=ok[j],
                                                safe=safe[j],**dict(zip(direct.MEASURES,d[j]))))
                        routes.append(dict(**tag,world=w,expert=",".join(map(str,pick)),
                                           masks=",".join(map(str,ids[np.arange(n),pick]))))
                    if mode.startswith(("two_","three_")):
                        assert feasible
                flags[mode]=feasible
                bounds.append(dict(**tag,feasible=feasible))
            for m in ("paired","free"):
                assert flags["two_"+m]<=flags["three_"+m]
            assert flags["two_paired"]<=flags["two_free"] and flags["three_paired"]<=flags["three_free"]
            assert flags["known_source"]<=flags["two_free"] and flags["joint"]<=flags["three_paired"]
        print(seed,stage,"verified",flush=True)
        if smoke:
            return
    dest=root/PROJECT/f"s{seed}"
    dest.mkdir(exist_ok=True,parents=True)
    for name,rows in (("bounds",bounds),("metrics",metrics),("choices",routes),("activity",activity)):
        pd.DataFrame(rows).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.smoke)
    else:
        for name in ("bounds","metrics","activity","choices"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.pivot(index=["seed","mode","boundary"],columns="stage",values="feasible").to_csv(HERE/"by_seed.csv")
