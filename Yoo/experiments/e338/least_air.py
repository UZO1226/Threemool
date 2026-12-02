"""Choose the least delivered airflow consistent with a reference candidate's predicted water."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e337"))
from tracking import HistoricalStudy, WORLDS, choose, floors, load_plans, observer, publish, scalings, simulate

PROJECT="e338_least_air"
ARMS=("water","tolerance","strict","minimum")


def decisions(options, nh, oxygen, arm):
    ref=choose(options,"water")
    if arm=="water":
        return ref
    rows=np.arange(len(ref))
    reference=nh[rows,ref,None]
    if arm=="minimum":
        accepted=np.ones(nh.shape,bool)
    else:
        margin={"tolerance":.05,"strict":0.}[arm]
        accepted=((nh<=4.) | (reference>4.)) & ((oxygen<=2.) | (oxygen[rows,ref,None]>2.))
        accepted &= nh <= reference+margin
    assert np.all(accepted[rows,ref])
    flow=options[:,:,2]
    lowest=np.where(accepted,flow,np.inf).min(axis=1,keepdims=True)
    return np.where(accepted & (flow==lowest),options[:,:,0],np.inf).argmin(axis=1)


def probe():
    opts=np.zeros((4,5,3))
    opts[:,:,0]=[0,3,2,1,4]
    opts[:,:,2]=[100,50,50,60,20]
    nh=np.array([[3.95,4.,4.,4.01,4.01],[4.02,4.02,4.02,4.02,4.08],
                 [3.,3.05,3.05,3.05,3.05],[4.,4.01,4.01,4.01,4.01]])
    oxygen=np.array([[2,2,2,2,2],[2,2.01,2,2.01,2],[2,2,2,2,2],[2.01,2,2,2,2]])
    np.testing.assert_array_equal(decisions(opts,nh,oxygen,"tolerance"),[2,2,4,0])
    np.testing.assert_array_equal(decisions(opts,nh,oxygen,"strict"),[0,2,0,0])
    np.testing.assert_array_equal(decisions(opts,nh,oxygen,"minimum"),[4]*4)


def verify(data, water, arm):
    for k in ("day","member","code","units"):
        np.testing.assert_array_equal(data[k],water[k])
    live=data["choice"]>=0
    np.testing.assert_array_equal(live,water["choice"]>=0)
    opts=data["options"][live]
    nh=data["pred_nh"][live]
    oxygen=data["pred_do"][live]
    picked=data["choice"][live]
    assert np.isfinite(opts).all() and np.isfinite(nh).all() and np.isfinite(oxygen).all()
    for opt,n,d,selected in zip(opts,nh,oxygen,picked,strict=True):
        ref=min(range(5),key=lambda i:(opt[i,0],opt[i,2],i))
        if arm=="water":
            best=ref
        else:
            allowed=list(range(5)) if arm=="minimum" else [
                i for i in range(5) if (n[i]>4)<=bool(n[ref]>4) and (d[i]>2)<=bool(d[ref]>2)
                and n[i]<=n[ref]+(.05 if arm=="tolerance" else 0.)]
            best=min(allowed,key=lambda i:(opt[i,2],opt[i,0],i))
        assert selected==best
    np.testing.assert_array_equal(opts[np.arange(len(opts)),picked,2],data["air"][live])
    changed=np.zeros(live.shape,bool)
    ref=choose(opts,"water")
    changed[live]=opts[np.arange(len(opts)),ref,2]!=data["air"][live]
    prefix=changed.cumsum(axis=1)==0
    for k in ("air","nh4","max_do"):
        np.testing.assert_array_equal(data[k][prefix],water[k][prefix])
    if arm=="water":
        for k in water:
            np.testing.assert_array_equal(data[k],water[k])


def run(root,seed,arms):
    study=HistoricalStudy(seed,root/PROJECT)
    dyn=observer(root)
    for stage in ("fit","check"):
        dates=study.dates[stage]
        plans=load_plans(root,seed,stage,dates)
        levels,_,_=floors(study,stage,dates)
        units=scalings(study,stage,dates)
        for world in WORLDS:
            cell=Path(f"s{seed}")/stage/world
            with np.load(root/"e337_pulse_tracking"/cell/"water.npz") as f:
                water=dict(f)
            folder=root/PROJECT/cell
            folder.mkdir(parents=True,exist_ok=True)
            for arm in arms:
                path=folder/(arm+".npz")
                if not path.exists():
                    shape=water["options"].shape[:3]
                    nh,oxygen=(np.zeros(shape) for _ in range(2))
                    def rule(t,active,options,predictions):
                        n=predictions[:,:,0]
                        d=predictions[:,:,2:].max(axis=2)
                        nh[active,t]=n
                        oxygen[active,t]=d
                        return decisions(options,n,d,arm)
                    data=simulate(study,world,dates,plans,levels,units,dyn,"water",decision_rule=rule)
                    data.update(pred_nh=nh,pred_do=oxygen)
                    verify(data,water,arm)
                    publish(path,**data)
                with np.load(path) as f:
                    verify(dict(f),water,arm)
                print(seed,stage,world,arm,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    probe()
    dest=a.root/PROJECT/f"s{a.seed}"
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(a.root,a.seed,a.arms)
