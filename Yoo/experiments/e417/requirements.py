"""Find the least number of affected routes for each within-route allowance."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e416"))
import price
sys.path.insert(0, str(HERE.parent / "e396"))
import exceptions

capacity = price.capacity
PROJECT = "e417_flow_requirements"
TABLES = ("bounds", "witness", "metrics", "floors")
COUNTS = np.array([mask.bit_count() for mask in range(16)])


def floors(case, ids):
    t = np.arange(120)[None,:]
    start = np.where(case.code, 6*((case.code-1)//3)+14, 95)[:,None]
    end = np.minimum(start+4,95)
    phases = {"before":t<start, "during":(t>=start)&(t<end), "remaining_day":(t>=end)&(t<95), "overnight":t>=95}
    assert (sum(m.astype(int) for m in phases.values())==1).all()
    phases.update(day=t<95, full=t<120)
    totals = {}
    for name,inside in phases.items():
        delta = ((case.paths[ids,:,:,2]>2).astype(int) - (case.neutral[:,:,2]>2)) * inside
        totals[name] = float(15*delta.sum(axis=-1).min(axis=0).mean())
    assert totals["full"] >= totals["day"]+totals["overnight"]-1e-9
    assert totals["day"] >= sum(totals[k] for k in ("before","during","remaining_day"))-1e-9
    nh = ((case.paths[ids,:,:,1]>4).astype(int)-(case.neutral[:,:,1]>4))
    totals["nh_full"] = float(15*nh.sum(axis=-1).min(axis=0).mean())
    return totals


def run(root,seed,stage):
    cases = {w:price.load(root,seed,stage,w) for w in price.pi.WORLDS}
    for key in ("day","member","code"):
        np.testing.assert_array_equal(getattr(cases["raw"],key),getattr(cases["refit"],key))
    cost = {w:capacity.contributions(c.paths,c.neutral) for w,c in cases.items()}
    prior = HERE.parent / "e414"
    old = pd.read_csv(prior/"bounds.csv").query("seed==@seed and stage==@stage").set_index(["mode","worlds"])
    old_floor = pd.read_csv(prior/"minima.csv").query('seed==@seed and stage==@stage and mode=="free" and end==120').set_index("world")
    records = {name:[] for name in TABLES}
    previous = {}
    for k in range(1,5):
        ids = np.flatnonzero(COUNTS<=k)
        for w,c in cases.items():
            minimum = floors(c,ids)
            if k==1:
                np.testing.assert_allclose([minimum["full"],minimum["nh_full"]],old_floor.loc[w,["min_do_minutes","min_nh_minutes"]].to_numpy(float),atol=1e-8)
            records["floors"].append(dict(seed=seed,stage=stage,k=k,world=w,**minimum))
        for group,worlds in (("paired",tuple(cases)),("raw",("raw",)),("refit",("refit",))):
            tag = dict(seed=seed,stage=stage,k=k,group=group)
            data = np.concatenate([cost[w][:,ids] for w in worlds],axis=2)
            answer = exceptions.minimum(data)
            feasible = answer is not None
            if k==1:
                key=("paired_member","raw+refit") if group=="paired" else ("free",group)
                assert bool(old.loc[key,"half"])==feasible
            changes = np.inf if not feasible else int(np.count_nonzero(answer))
            assert (changes==0) == (data[:,0].sum(axis=0)<=exceptions.LIMIT+1e-10).all()
            assert changes <= previous.get(group,np.inf)
            previous[group] = changes
            records["bounds"].append(dict(**tag,feasible=feasible,changes=int(changes) if feasible else None))
            if not feasible:
                continue
            masks = ids[answer]
            for w in worlds:
                c=cases[w]
                rows=np.arange(len(masks))
                actual=np.zeros(len(rows),int)
                for slot in range(4):
                    width=1<<slot
                    node=width-1+(masks & (width-1))
                    low,high=c.actions[node,rows,:2].T
                    actual+=((masks & width)!=0)&(high>low)
                assert (actual<=k).all()
                for i in np.flatnonzero(masks):
                    records["witness"].append(dict(**tag,world=w,day=c.day[i],member=c.member[i],
                                                   mask=masks[i],changed_steps=actual[i]))
                for stop in capacity.ENDS:
                    ref=capacity.report.physical(c.neutral,stop).mean(0)
                    delta=capacity.report.physical(c.paths[masks,rows],stop).mean(0)-ref
                    saving=-100*delta[0]/ref[0]
                    assert saving>=.5-1e-8 and (delta[1:]<=exceptions.LIMIT[1:]+1e-8).all()
                    records["metrics"].append(dict(**tag,world=w,end=stop,saving_pct=saving,
                                                  **dict(zip(capacity.report.MEASURES,delta))))
        assert previous["paired"] >= max(previous["raw"],previous["refit"])
    out=root/PROJECT/f"s{seed}"/stage
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in records.items():
        columns = ["seed","stage","k","group","world","day","member","mask","changed_steps"] if name=="witness" else None
        pd.DataFrame(rows,columns=columns).to_csv(out/(name+".csv"),index=False)
    print(seed,stage,"verified",flush=True)


def summarize(root):
    for name in TABLES:
        data=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/t/(name+".csv")) for s in range(10,15) for t in ("fit","check")])
        data.to_csv(HERE/(name+".csv"),index=False)
        if name=="bounds":
            df=data.pivot(index=["seed","k","stage"],columns="group",values="feasible")
            df["free"]=df.raw & df.refit
            df.groupby(["seed","k"])[["paired","free"]].all().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--stage",choices=("fit","check"))
    args=p.parse_args()
    if args.seed is None:
        summarize(args.root)
    else:
        exceptions.test()
        run(args.root,args.seed,args.stage)
