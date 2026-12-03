"""Measure the capacity of one guarded pulse in four late slots."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("late_pulse_parent",HERE.parent/"e488"/"recovery.py")
late=importlib.util.module_from_spec(spec)
spec.loader.exec_module(late)
sys.path.insert(0,str(HERE.parent/"e341"))
import capacity
sys.path.insert(0,str(HERE.parent/"e472"))
import information

PROJECT="e494_daytime_single_pulse_capacity"
METHODS=("original",)+tuple(f"{sign}{i}" for i in range(4) for sign in ("cut","raise"))
pi=late.pi


def pulse(code,method):
    start=np.where(code>0,12+6*((code-1)//3),120)
    direction=0 if method=="original" else (1 if method.startswith("raise") else -1)
    offset=0 if method=="original" else int(method[-1])
    return start,start+14+offset,direction


def simulate(study,stage,world,code,mask,method):
    start,slot,direction=pulse(code,method)
    selected=np.zeros((len(code),120),bool)
    def target(t,obs,log,base,goal):
        wanted=np.clip(base+direction*pi.LIMIT,0,pi.AIR_MAX)
        return np.where((t==slot)&(t<95),wanted,goal)
    def choose(t,obs,log,base,goal,proposed,allowed):
        s=t-start-2
        high=(mask & (1<<np.clip(s,0,3)))!=0
        early=((t==start)&(proposed<base)) | ((s>=0)&(s<4)&np.where(high,proposed>base,proposed<base))
        selected[:,t]=(t==slot)&(t<95)&allowed
        return early|selected[:,t]
    trace,audit=pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,
                            flow_target=target,recovery_switch=choose)
    return trace,audit,selected


def check(trace,audit,selected,parent,code,method):
    start,slot,direction=pulse(code,method)
    base,goal,proposal=audit.transpose(2,0,1)
    time=np.arange(120)
    changed=(trace!=parent).any(2)
    expected=np.zeros_like(selected)
    active=np.flatnonzero((code>0)&(slot<95))
    s=slot[active]
    nominal=base[active,s]
    request=np.clip(nominal+direction*pi.LIMIT,0,pi.AIR_MAX)
    np.testing.assert_array_equal(request,goal[active,s])
    realized=proposal[active,s]-nominal
    expected[active,s]=(realized*direction>0)&(np.abs(realized)<=np.abs(request-nominal))
    np.testing.assert_array_equal(selected,expected)
    assert not selected[:,95:].any()
    np.testing.assert_array_equal(changed.any(1),selected.any(1))
    np.testing.assert_array_equal(changed.argmax(1),selected.argmax(1))
    after=time>=slot[:,None]
    direct=np.where(selected,trace[:,:,0]-base,0.)*.25
    other=np.where(after,base-parent[:,:,0],0.)*.25
    total=(trace[:,:,0]-parent[:,:,0])*.25
    np.testing.assert_allclose(total,direct+other,atol=1e-9,rtol=0)
    return dict(events=int(selected.sum()),eligible=len(active),active=int((code>0).sum()),direct_m3=direct.sum(1).mean(),
                other_day_m3=other[:,:95].sum(1).mean(),other_next_m3=other[:,95:].sum(1).mean(),
                carry_m3=total.sum(1).mean())


def analyze(root,seed):
    tables=([],[],[],[])
    base=root/PROJECT/f"s{seed}"
    for stage in ("fit","check"):
        cells={}
        for w in pi.WORLDS:
            with np.load(root/"e325_overnight"/base.name/stage/w/"neutral.npz") as n:
                day,member=n["day"],n["member"]
                neutral=np.stack([n[k] for k in ("air","nh4","max_do")],axis=-1)
            records=[]
            for method in METHODS:
                with np.load(base/f"{stage}_{w}_{method}.npz") as f:
                    for key,v in (("day",day),("member",member)):
                        np.testing.assert_array_equal(f[key],v)
                    records.append(f["trace"])
            paths=np.stack(records)
            cells[w]=(day,member,paths,neutral,capacity.contributions(paths,neutral))
        for mode,subset in (("calendar",cells),("free",{"raw":cells["raw"]}),("free",{"refit":cells["refit"]})):
            capacity.evaluate(subset,mode,dict(seed=seed,stage=stage),tables)
            groups=day if mode=="calendar" else np.arange(len(day))
            cost=np.stack([np.concatenate([v[-1][groups==g].sum(0) for v in subset.values()],axis=1)
                           for g in np.unique(groups)])
            assert tables[0][-1]["half"]==(information.feasible(cost,False) is not None)
    names=("bounds","witness","selected_metrics","minima")
    cols=(None,["seed","stage","mode","world","day","member","action"],
          ["seed","stage","mode","world","end","saving_pct",*capacity.report.MEASURES],None)
    for name,rows,columns in zip(names,tables,cols):
        pd.DataFrame(rows,columns=columns).to_csv(base/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        late.run(a.root,a.seed,a.pilot,parent_method="one_hour",project=PROJECT,methods=METHODS,
                 simulate_fn=simulate,check_fn=check)
        if not a.pilot:
            analyze(a.root,a.seed)
    else:
        for name in ("bounds","witness","selected_metrics","minima","activity","metrics"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.groupby(["seed","mode","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
