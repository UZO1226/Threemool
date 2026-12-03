"""Share or separate the volume allowed for opposite guarded aeration corrections."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e566 import budget
from e567 import bounds

CAP,DT,dose=budget.CAP,budget.DT,budget.dose
PROJECT="e568_two_sided_volume"
METHODS=("cut","separate","absolute","equal_absolute")


class Meter(budget.Budget):
    def allowances(self):
        if self.method=="equal_absolute":
            return CAP/3,CAP/3
        if self.method=="absolute":
            available=np.maximum(0., CAP-self.used-self.cut)
            return available,available
        negative=np.maximum(0.,CAP-self.cut)
        positive=np.maximum(0.,CAP-self.used) if self.method=="separate" else np.inf
        return negative,positive


def check(trace,audit,baseline,info,method):
    days,members,code,_,state,original,_=info
    rows=np.flatnonzero(state["neighbors"]>0)
    t0=15+6*((code[rows]-1)//3)
    total=np.zeros((len(rows),2))
    prefix=state["at45"][rows].copy()
    for j in range(3):
        t=t0+j
        a,h,o=trace[rows,t-1].T
        a0,h0,o0=trace[rows,t-2].T
        h,o,h0,o0=(v.astype(np.float32).astype(float) for v in (h,o,h0,o0))
        base,goal,candidate=audit[rows,t].T
        unbounded=np.clip(a+4000*(h-h0)+1600*(h-3.2),0,9000)
        if method=="absolute":
            lo=hi=np.maximum(0.,CAP-total.sum(1))
        elif method=="equal_absolute":
            lo=hi=CAP/3
        else:
            lo=np.maximum(0.,CAP-total[:,0])
            hi=np.maximum(0.,CAP-total[:,1]) if method=="separate" else np.inf
        np.testing.assert_allclose(goal,np.clip(unbounded,base-lo/DT,base+hi/DT),rtol=0,atol=1e-8)
        if j:
            for i,r in enumerate(rows):
                rule=state["rule60" if j==1 else "rule75"][r]
                prefix[i]=dose.allowed_action(int(rule),(h[i]-h0[i],o0[i]-o[i],a0[i]-a[i]),
                                            int(state["parent"][r]),int(prefix[i])%(1<<(j+1)),j+1)
        wanted=base+np.clip(goal-base,-dose.pi.LIMIT,dose.pi.LIMIT)
        change=candidate-base
        high=(prefix & (1<<(j+1)))!=0
        valid=np.where(high,change>0,change<0) & (change*(wanted-base)>0) & (abs(change)<=abs(wanted-base))
        delivered=trace[rows,t,0]
        np.testing.assert_array_equal(delivered,np.where(valid,candidate,base))
        signed=DT*(delivered-base)
        total+=np.stack((np.maximum(0.,-signed),np.maximum(0.,signed)),axis=1)
    starts=np.where(code,15+6*((code-1)//3),120)
    before=(np.arange(120)<starts[:,None]) | (state["neighbors"][:,None]==0)
    np.testing.assert_array_equal(trace[before],baseline[before])
    assert (total[:,0]<=CAP+1e-8).all()
    if method!="cut":
        assert (total[:,1]<=CAP+1e-8).all()
    if method in ("absolute","equal_absolute"):
        assert (total.sum(1)<=CAP+1e-8).all()
    return rows,t0,total


def compare_signs(paths,rows,start):
    sep,base=paths["separate"]
    absolute,_=paths["absolute"]
    changed=(sep!=absolute).any(axis=2)
    active=changed.any(1)
    first=changed.argmax(1)
    position={r:t for r,t in zip(rows,start)}
    for r in np.flatnonzero(active):
        t=first[r]
        assert position[r]<t<position[r]+3
        np.testing.assert_array_equal(absolute[r,:t],sep[r,:t])
        prior=sep[r,position[r]:t,0]-base[r,position[r]:t]
        direction = np.sign(sep[r,t,0]-base[r,t])
        if direction == 0:
            direction = np.sign(absolute[r,t,0]-base[r,t])
        assert direction != 0 and (direction*prior < 0).any()
    return active


def run(root,seed,pilot):
    study=dose.pi.HistoricalStudy(seed,root/PROJECT)
    folder=f"s{seed}"
    metrics,events,limits=[],[],[]
    old=pd.read_csv(bounds.HERE/"bounds.csv").query("seed==@seed and method=='four'").set_index(["stage","scope"])
    for stage in ("fit","check"):
        cases=[]
        for world in dose.pi.WORLDS:
            info=dose.program(root,folder,stage,world)
            days,members,code,initial,state,original,baseline=info
            with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
                np.testing.assert_array_equal(f["day"],days)
                np.testing.assert_array_equal(f["member"],members)
                neutral=np.stack([f[k] for k in ("air","nh4","max_do")],axis=2)
            paths={}
            for method in METHODS:
                dest=study.out/f"{stage}_{world}_{method}.npz"
                if dest.exists():
                    with np.load(dest) as f:
                        for k,v in (("day",days),("member",members),("code",code)):
                            np.testing.assert_array_equal(f[k],v)
                        trace,audit=f["trace"],f["audit"]
                else:
                    start=np.where(code,15+6*((code-1)//3),120)
                    meter=Meter(method,start,state["neighbors"]>0)
                    _,trace,audit,_=dose.simulate(study,stage,world,code,initial,state,original,"full",constrain_goal=meter)
                rows,t0,volume=check(trace,audit,baseline,info,method)
                if not dest.exists():
                    np.testing.assert_allclose(volume,np.column_stack((meter.cut[rows],meter.used[rows])),rtol=0,atol=1e-8)
                    dose.pi.publish(dest,day=days,member=members,code=code,trace=trace,audit=audit)
                paths[method]=(trace,audit[:,:,0])
                key=dict(seed=seed,world=world,stage=stage,method=method)
                metrics.extend(budget.measures(trace,neutral,key))
                changed=(trace!=baseline).any(axis=(1,2))
                events.extend(dict(**key,day=days[r],member=members[r],cut=v[0],raise_volume=v[1],changed=changed[r])
                              for r,v in zip(rows,volume))
            different=compare_signs(paths,rows,t0)
            for entry,r in zip(events[-2*len(rows):-len(rows)],rows):
                assert entry["method"]=="absolute"
                entry["cross_sign_changed"]=bool(different[r])
            print(seed,stage,world,"four volume rules and cross-sign paths verified",flush=True)
            if pilot:
                return
            cases.append(bounds.load(root,seed,stage,world,[(m,PROJECT) for m in METHODS]))
        for k in (4,8):
            arms=np.broadcast_to(np.arange(k)[:,None],(k,len(cases[0][0])))
            result=bounds.components.bound(cases,[arms,arms])
            for scope,value in zip(("shared","independent"),result):
                ref=old.loc[stage,scope]
                previous=ref.saving if ref.water else -np.inf
                if k==4:
                    np.testing.assert_allclose(value,previous,rtol=0,atol=2e-7)
                assert value>=previous-2e-7
                limits.append(dict(seed=seed,stage=stage,methods=k,scope=scope,water=np.isfinite(value),
                                   saving=value if np.isfinite(value) else np.nan,half=value>=.5-1e-8))
    for name,records in (("metrics",metrics),("volume",events),("bounds",limits)):
        pd.DataFrame(records).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","volume","bounds"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                b=d.groupby(["seed","method","stage"]).half.all().unstack()
                b["joint"]=b.fit & b.check
                b.to_csv(HERE/"by_seed.csv")
