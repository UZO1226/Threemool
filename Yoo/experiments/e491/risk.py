"""Spend a limited late flow correction at a single measured water-limit risk."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("late_flow_impl",HERE.parent/"e488"/"recovery.py")
late=importlib.util.module_from_spec(spec)
spec.loader.exec_module(late)
pi=late.pi
PROJECT="e491_two_limit_late_control"
METHODS=("original","level","cut","raise","trend")


def simulate(study,stage,world,code,mask,method):
    start=np.where(code>0,12+6*((code-1)//3),120)
    used=np.zeros(len(code),int)
    selected=np.zeros((len(code),120),bool)
    def target(t,obs,log,base,goal):
        active=(t>=start+14)&(t<95)
        if not active.any():
            return goal
        water=np.column_stack((obs[:,0],obs[:,2:5].max(1))).astype(float)
        if method!="level":
            prev=log[-2][:,1:].astype(np.float32).astype(float)
            water=np.maximum(water,2*water-prev)
        nh,oxygen=(water>[4.,2.]).T
        up=nh & ~oxygen & (method not in ("cut","original"))
        down=oxygen & ~nh & (method not in ("raise","original"))
        direction=up.astype(int)-down.astype(int)
        request=np.clip(base+direction*pi.LIMIT,0.,pi.AIR_MAX)
        return np.where(active,request,goal)

    def choose(t,obs,log,base,goal,proposed,allowed):
        slot=t-start-2
        high=(mask&(1<<np.clip(slot,0,3)))!=0
        early=((t==start)&(proposed<base)) | ((slot>=0)&(slot<4)&np.where(high,proposed>base,proposed<base))
        take=(slot>=12)&(t<95)&(used<4)&allowed
        selected[:,t]=take
        used[:]+=take
        return early|take
    trace,audit=pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,
                            flow_target=target,recovery_switch=choose)
    return trace,audit,selected


def check(trace,audit,selected,parent,code,method):
    start=np.where(code>0,26+6*((code-1)//3),120)
    t=np.arange(120)
    base,goal,actual=audit.transpose(2,0,1)
    late_window=(t>=start[:,None])&(t<95)
    post=t>=start[:,None]
    assert (~selected|late_window).all() and (selected.sum(1)<=4).all()
    for i,s in enumerate(start):
        events=np.flatnonzero(selected[i])
        first=events[0] if len(events) else 120
        np.testing.assert_array_equal(trace[i,:first],parent[i,:first])
        count=0
        for slot in range(s,95):
            water=trace[i,slot-1,1:].astype(np.float32).astype(float)
            prev=trace[i,slot-2,1:].astype(np.float32).astype(float)
            risk=water if method=="level" else water+np.maximum(water-prev,0)
            nh,do=risk>[4,2]
            sign=0
            if nh and not do and method in ("level","trend","raise"):
                sign=1
            if do and not nh and method in ("level","trend","cut"):
                sign=-1
            wanted=np.clip(base[i,slot]+sign*pi.LIMIT,0,pi.AIR_MAX)
            assert wanted==goal[i,slot]
            delta=actual[i,slot]-base[i,slot]
            go=count<4 and delta*sign>0 and abs(delta)<=abs(wanted-base[i,slot])
            assert go==selected[i,slot]
            assert trace[i,slot,0]==(actual[i,slot] if go else base[i,slot])
            count+=int(go)
    direct=np.where(selected,trace[:,:,0]-base,0.)*.25
    other=np.where(post,base-parent[:,:,0],0.)*.25
    total=(trace[:,:,0]-parent[:,:,0])*.25
    np.testing.assert_allclose(direct+other,total,rtol=0,atol=1e-8)
    return dict(events=int(selected.sum()),paths=int(selected.any(1).sum()),cuts=int((direct<0).sum()),
                raises=int((direct>0).sum()),direct_m3=direct.sum(1).mean(),other_day_m3=other[:,:95].sum(1).mean(),
                other_next_m3=other[:,95:].sum(1).mean(),carry_m3=total.sum(1).mean())


def report(root):
    times=[]
    for seed in range(10,15):
        folder=f"s{seed}"
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                name=f"{stage}_{world}"
                with np.load(root/late.PROJECT/folder/f"{name}_high_four.npz") as old:
                    before=old["selected"]
                    active=old["code"]>0
                    a=np.where(before.any(1),before.argmax(1),120)
                for method in METHODS[1:]:
                    with np.load(root/PROJECT/folder/f"{name}_{method}.npz") as new:
                        flags=new["selected"]
                        b=np.where(flags.any(1),flags.argmax(1),120)
                    both=active&(a<120)&(b<120)
                    times.append(dict(seed=seed,stage=stage,world=world,method=method,active=int(active.sum()),
                                      earlier=int((both&(b<a)).sum()),later=int((both&(b>a)).sum()),
                                      tied=int((both&(a==b)).sum()),new_only=int(((a==120)&(b<120)).sum()),
                                      old_only=int(((a<120)&(b==120)).sum()),neither=int((active&(a==b)&(b==120)).sum())))
    pd.DataFrame(times).to_csv(HERE/"onset.csv",index=False)
    for name in ("metrics","activity"):
        d=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
        d.to_csv(HERE/f"{name}.csv",index=False)
        if name=="metrics":
            d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        late.run(a.root,a.seed,a.pilot,project=PROJECT,methods=METHODS,simulate_fn=simulate,check_fn=check)
