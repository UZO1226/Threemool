"""Enumerate load thresholds and measured response partitions on the paired paths."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e472"))
import information as info
sys.path.insert(0,str(HERE.parent/"e479"))
import allocation

METHODS = ("load","nh","shifted_nh","do","air")


def read(root, seed, stage, world, timing):
    day,member,code,_,costs,paths,neutral = info.read(root,seed,stage,world)
    active = np.flatnonzero(code>0)
    with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
        flow = f["sensors"][0,active,5].astype(float)
    t = 14+6*((code[active]-1)//3)
    concentration = []
    for i,step in zip(active,t):
        rec = timing.loc[(seed,stage,day[i])]
        assert rec.step==step
        concentration.append(float(np.float32(rec.current/50.)))
    before = paths[0,active,t-3,1:].astype(np.float32)
    now = paths[0,active,t-1,1:].astype(np.float32)
    for offset in (1,2,3):
        pre=paths[:,active,t-offset]
        np.testing.assert_array_equal(pre,np.broadcast_to(pre[:1],pre.shape))
    nh,oxygen = (now>before).T
    shifted = nh.copy()
    for d in np.unique(day[active]):
        rows=np.flatnonzero(day[active]==d)
        rows=rows[np.argsort(member[active][rows])]
        np.testing.assert_array_equal(member[active][rows],np.arange(5))
        shifted[rows]=np.roll(nh[rows],1)
    indicator = dict(load=np.zeros(len(active),int),nh=nh,shifted_nh=shifted,do=oxygen,
                     air=paths[0,active,t-1,0]>paths[0,active,t-2,0])
    assert (costs[code==0]==0).all()
    return dict(day=day,member=member,active=active,load=flow*concentration,indicator=indicator,
                costs=costs[active].reshape(len(active),len(info.MASKS),8),paths=paths,neutral=neutral)


def search(cells, method, verify_all):
    two = method!="load"
    leaves = 4 if two else 2
    table = allocation.assignments(leaves,len(info.MASKS))
    load = np.unique(np.concatenate([c["load"] for c in cells]))
    best_key = None
    answer = None
    for edge in np.r_[load[1:],np.inf]:
        sums = []
        for c in cells:
            g = (c["load"]>=edge).astype(int)
            if two:
                g = 2*g + c["indicator"][method]
            b = np.stack([c["costs"][g==j].sum(0) for j in range(leaves)])
            totals = sum(b[j,table[:,j]] for j in range(leaves))
            sums.append(totals)
            if verify_all:
                # Independently evaluate each rule by indexing every path directly.
                for start in range(0,len(table),128):
                    batch = table[start:start+128]
                    direct = c["costs"][np.arange(len(g)),batch[:,g]].sum(1)
                    np.testing.assert_allclose(direct,totals[start:start+len(batch)],rtol=0,atol=1e-8)
        values=np.concatenate(sums,axis=1).reshape(len(table),-1,4)
        violation=np.maximum((values-info.LIMIT)/allocation.UNIT,0.).max(axis=(1,2))
        air=values[:,:,0].max(1)
        idx=allocation.best(violation,air,np.zeros(len(table)))
        key=(round(float(violation[idx]),9),round(float(air[idx]),9))
        if best_key is None or key<best_key:
            best_key=key
            answer=(edge,table[idx],values[idx])
    return answer


def audit(c, method, edge, rule):
    g=(c["load"]>=edge).astype(int)
    if method!="load":
        g=2*g+c["indicator"][method]
    choice=np.zeros(len(c["day"]),int)
    choice[c["active"]]=rule[g]
    trace=c["paths"][choice,np.arange(len(choice))]
    out=[]
    for end in (95,120):
        ref=info.assign.raw.measures(c["neutral"][:,:end]).mean(0)
        diff=info.assign.raw.measures(trace[:,:end]).mean(0)-ref
        diff[0]*=100/ref[0]
        out.append(diff)
    return np.stack(out)


def run(root,seed,pilot):
    timing=pd.read_csv(HERE.parent/"e478"/"timing.csv").set_index(["seed","stage","day"])
    periods=("fit",) if pilot else ("fit","check")
    data={(s,w):read(root,seed,s,w,timing) for s in periods for w in info.assign.WORLDS}
    for s in periods:
        a,b=[data[s,w] for w in info.assign.WORLDS]
        for k in ("day","member","active","load"):
            np.testing.assert_array_equal(a[k],b[k])
    counts,metrics=[],[]
    for name in (*periods, *(("both",) if not pilot else ())):
        keys=[k for k in data if name=="both" or k[0]==name]
        for method in METHODS:
            cells=[data[k] for k in keys]
            edge,rule,expected=search(cells,method,pilot and method=="nh")
            actual=np.concatenate([audit(c,method,edge,rule) for c in cells])
            np.testing.assert_allclose(expected,actual,rtol=0,atol=1e-8)
            v=np.maximum((actual-info.LIMIT)/allocation.UNIT,0.).max()
            ctx=dict(seed=seed,period=name,method=method)
            counts.append(dict(**ctx,passed=v<=1e-9,violation=v,min_pct=-actual[:,0].max(),edge=edge,
                               rule=" ".join(str(i) for i in info.MASKS[rule])))
            for (s,w), endpoints in zip(keys,actual.reshape(-1,2,4)):
                for end,(air,nh,do,avg) in zip(("day","carry"),endpoints):
                    metrics.append(dict(**ctx,stage=s,world=w,endpoint=end,saving_pct=-air,nh=nh,do=do,mean_nh4=avg))
        print(seed,name,"verified",flush=True)
    if not pilot:
        b=pd.DataFrame(counts)
        for name,g in b.groupby("period"):
            base=g[g.method=="load"].iloc[0]
            assert (g.violation<=base.violation+1.1e-9).all()
        for _,g in b.groupby("method"):
            both=g[g.period=="both"].iloc[0]
            assert (both.violation+1.1e-9>=g.violation).all()
        dest=root/"e483_crossed_response_bounds"/f"s{seed}"
        dest.mkdir(exist_ok=True,parents=True)
        b.to_csv(dest/"bounds.csv",index=False)
        pd.DataFrame(metrics).to_csv(dest/"metrics.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","metrics"):
            pd.concat([pd.read_csv(a.root/"e483_crossed_response_bounds"/f"s{s}"/f"{name}.csv") for s in range(10,15)]
                      ).to_csv(HERE/f"{name}.csv",index=False)
