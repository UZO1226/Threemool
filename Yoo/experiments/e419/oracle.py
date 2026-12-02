"""Separate forecast error from the air effect of later flow decisions."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e418"))
import rebound

prior=rebound.prior
capacity=prior.capacity
METHODS=("immediate","following_low","following_policy")
PROJECT="e419_exact_air"


def grid(items,method):
    cutoffs=[np.array([0.,np.nextafter(0.,1.),np.inf])]
    for item in items:
        for node,slot in enumerate(rebound.SLOTS):
            a=item.case.actions[node]
            gap=a[:,1]>a[:,0]
            gain=a[:,2]-a[:,3]
            if method=="following_policy":
                width=1<<slot
                prefix=node-(width-1)
                left=item.volume[prefix::2*width]
                right=item.volume[prefix+width::2*width]
                costs=(right[:,None,:]-left[None,:,:])/rebound.VOLUME
            else:
                costs=(item.step if method=="immediate" else item.target)[node]
            ratio=np.divide(gain,costs,out=np.zeros_like(costs),where=gap&(costs!=0))
            valid=ratio[(ratio>0)&np.isfinite(ratio)]
            cutoffs.append(valid)
    crossings=np.unique(np.concatenate(cutoffs))
    return np.r_[-1.,np.unique(np.r_[crossings,np.nextafter(crossings,np.inf)])[::-1]]


def backward(actions,volume,prices):
    rows=np.arange(actions.shape[1])
    shape=(len(prices),len(rows))
    leaves=[np.broadcast_to(i,shape) for i in range(16)]
    for slot in range(3,-1,-1):
        width=1<<slot
        next_leaves=[]
        for prefix in range(width):
            left,right=leaves[prefix],leaves[prefix+width]
            cost=(volume[right,rows]-volume[left,rows])/rebound.VOLUME
            a=np.broadcast_to(actions[width-1+prefix],(*shape,5))
            high=rebound.choose(a,cost,prices[:,None])
            next_leaves.append(np.where(high,right,left))
        leaves=next_leaves
    return leaves[0]


@dataclass
class Item:
    case: prior.Case
    volume: np.ndarray
    step: np.ndarray
    target: np.ndarray
    cost: np.ndarray


def routes(item,method,prices):
    if method=="following_policy":
        return backward(item.case.actions,item.volume,prices)
    return rebound.route(item.case.actions,item.step if method=="immediate" else item.target,prices[:,None])


def solve(seed,items,method):
    options=grid(items.values(),method)
    scopes={"fit":("fit",),"check":("check",),"common":("fit","check")}
    best={k:(-1.,-np.inf) for k in scopes}
    for i in range(0,len(options),128):
        prices=options[i:i+128]
        totals={}
        for key,item in items.items():
            pick=routes(item,method,prices)
            totals[key]=item.cost[np.arange(len(item.case.day)),pick].sum(axis=1)
        for scope,allowed in scopes.items():
            values=np.concatenate([v for (stage,_),v in totals.items() if stage in allowed],axis=1)
            legal=(values[...,1:]<=capacity.LIMIT[1:]+1e-10).all(axis=(1,2))
            scores=np.where(legal,-values[...,0].max(axis=1),-np.inf)
            for p,value in zip(prices,scores):
                if value>best[scope][1]+1e-10:
                    best[scope]=(p,value)
    assert best["common"][1]<=min(best["fit"][1],best["check"][1])+1e-8
    records,metrics=[],[]
    for scope,(p,score) in best.items():
        tag=dict(seed=seed,method=method,scope=scope)
        feasible=np.isfinite(score)
        records.append(dict(**tag,options=len(options),feasible=feasible,price=p if feasible else None,
                            minimum=score if feasible else None,half=feasible and score>=.5-1e-8))
        if not feasible:
            continue
        savings=[]
        for (stage,w),item in items.items():
            if stage not in scopes[scope]:
                continue
            c=item.case
            picks=routes(item,method,np.array([p]))[0]
            trace=c.paths[picks,np.arange(len(picks))]
            for end in capacity.ENDS:
                ref=capacity.report.physical(c.neutral,end).mean(0)
                delta=capacity.report.physical(trace,end).mean(0)-ref
                saving=-100*delta[0]/ref[0]
                assert (delta[1:]<=capacity.LIMIT[1:]+1e-8).all()
                metrics.append(dict(**tag,stage=stage,world=w,end=end,saving_pct=saving,
                                    **dict(zip(capacity.report.MEASURES,delta))))
                savings.append(saving)
        np.testing.assert_allclose(min(savings),score,rtol=0,atol=1e-8)
    return records,metrics


def test():
    rng=np.random.default_rng(419)
    a=rng.uniform(size=(15,3,5))
    a[...,0]=0.
    a[...,1]=1.
    a[...,4]=0.
    volume=rng.normal(size=(16,3))*rebound.VOLUME
    def walk(row,slot,prefix,price):
        if slot==4:
            return prefix
        width=1<<slot
        left=walk(row,slot+1,prefix,price)
        right=walk(row,slot+1,prefix+width,price)
        l,h,lr,hr,base=a[width-1+prefix,row]
        cost=(volume[right,row]-volume[left,row])/rebound.VOLUME
        gain=lr-hr
        if price < 0:
            hi=False
        elif price == 0:
            hi=gain>0 or (gain==0 and base==h)
        elif np.isposinf(price):
            hi=cost<0 or (cost==0 and gain>0)
        elif cost==0:
            hi=gain>0
        else:
            hi=(price<gain/cost) if cost>0 else (price>gain/cost)
        return right if h>l and hi else left
    from types import SimpleNamespace
    item=SimpleNamespace(case=SimpleNamespace(actions=a),volume=volume)
    options=grid([item],"following_policy")
    actual=backward(a,volume,options)
    expected=[[walk(row,0,0,p) for row in range(3)] for p in options]
    np.testing.assert_array_equal(actual,expected)
    ordered=np.unique(options[(options>=0)&np.isfinite(options)])
    left,right=ordered[:-1],ordered[1:]
    middle=left+(right-left)/2
    inner=(left<middle)&(middle<right)
    np.testing.assert_array_equal(backward(a,volume,left[inner]),backward(a,volume,middle[inner]))


def run(root,seed):
    items={}
    for stage in ("fit","check"):
        for w in prior.pi.WORLDS:
            c=prior.load(root,seed,stage,w)
            s=rebound.samples(c)
            volume=c.paths[:,:,:,0].sum(axis=-1)*.25
            for node in range(7,15):
                prefix=node-7
                np.testing.assert_array_equal((volume[8+prefix]-volume[prefix])/rebound.VOLUME,s.target[node])
            item=Item(c,volume,s.step,s.target,capacity.contributions(c.paths,c.neutral))
            np.testing.assert_array_equal(backward(c.actions,volume,np.array([0.]))[0],
                                          prior.route(c.actions,np.zeros(len(c.day))))
            items[stage,w]=item
    records,metrics=[],[]
    for method in METHODS:
        results,measured=solve(seed,items,method)
        if method=="immediate":
            old=pd.read_csv(root/prior.PROJECT/f"s{seed}"/"rules.csv").query('scope=="shared_oracle"').iloc[0]
            common=next(r for r in results if r["scope"]=="common")
            if old.feasible:
                assert common["feasible"] and common["minimum"]>=old.minimum-1e-8
        records.extend(results)
        metrics.extend(measured)
    dest=root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(dest/"bounds.csv",index=False)
    pd.DataFrame(metrics,columns=["seed","method","scope","stage","world","end","saving_pct",*capacity.report.MEASURES]).to_csv(dest/"metrics.csv",index=False)
    print(seed,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--test",action="store_true")
    args=p.parse_args()
    test()
    if args.seed is not None:
        run(args.root,args.seed)
    elif not args.test:
        for name in ("bounds","metrics"):
            pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/(name+".csv")) for s in range(10,15)]).to_csv(HERE/(name+".csv"),index=False)
