"""Measure which fixed terminal feedback rules preserve the earlier commands' opportunity."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e551 import exceptions
from e555 import paired_control as pair

rp = pair.rp
PROJECT = "e556_terminal_feedback"
METHODS = ("inherited","low","high","nh","do","flow","estimated")


def last_label(method,ctx,ids,x,histories,date,blocked):
    if method=="estimated":
        return rp.choose(histories,ctx,2,ids,int(ids[0]),x,date,blocked)[0]
    flag = {"inherited":0,"low":1,"high":2}.get(method)
    if flag is None:
        rule = {"nh":2,"do":3,"flow":4}[method]
        flag = 1+int(rp.policies.high(rule,(x[2],-x[3],x[5]),(ctx[0]>>3)&1))
    return int(ids[flag])


def setup(root,study,seed,stage,world,histories):
    case,menu,_ = rp.available.add_direction(root,study,seed,stage,world)
    paths = exceptions.sources(case,menu,seed,stage,world)
    data = rp.summarize(*case[:3],case[5],case[6])
    banks = exceptions.limited(case,menu,paths,("old","new","cross"),"free")
    rows = np.arange(len(data.day))
    # Translate the menu's physical branches back to their nominal prefix for terminal feedback.
    old = paths["old"]
    start_air = data.flow[0,menu[old,rows],rows]
    arms = np.stack([np.where(data.flow[0,menu[paths[k],rows],rows]!=start_air,paths[k],old)//9
                     for k in ("old","new","cross")])
    prefixes = np.vstack([9*a+3*j for a in arms for j in range(3)])
    whole = np.vstack([menu[p+f,rows] for p in prefixes for f in range(3)])
    np.testing.assert_array_equal(whole,banks[:27])
    folder = root/pair.PROJECT/f"s{seed}"
    source = pd.read_csv(folder/"decisions.csv").query("world==@world and stage==@stage and method=='guard'")
    assert (source.history>0).all()
    log = source.set_index(["day","member"]).reindex(list(zip(case[0],case[1])),fill_value=0)
    actual = log.at60.to_numpy(int)
    np.testing.assert_array_equal(actual//9,arms[0])
    np.testing.assert_array_equal(actual%3,0)
    day,member,code,_,state,_,_ = rp.first.dose.program(root,f"s{seed}",stage,world)
    with np.load(root/"e541_feedback_magnitude"/f"s{seed}"/f"{stage}_{world}_full.npz") as f:
        np.testing.assert_array_equal(f["day"],day)
        audit = f["audit"]
    dates = np.unique(data.day)
    blocked = np.unique(np.r_[dates-1,dates,dates+1])
    labels = {m:np.tile(rp.OPTIONS[::3,None],(1,len(rows))) for m in METHODS}
    for r in np.flatnonzero(state["neighbors"]):
        ctx = tuple(int(state[k][r]) for k in ("parent","at45","rule60","rule75"))
        ctx = (ctx[0],ctx[1]%4,*ctx[2:])
        t = 15+6*((code[r]-1)//3)
        base,goal,cand = audit[r,t]
        wanted = rp.first.pi.limits(base,goal,"both")
        signed = cand-base if rp.first.pi.inside(cand-base,wanted-base) else 0.
        for j,p in enumerate(rp.OPTIONS[::3]):
            ids = rp.OPTIONS[p:p+3]
            obs = data.features[2,menu[p,r],r]
            np.testing.assert_array_equal(data.features[2,menu[ids,r],r],np.broadcast_to(obs,(3,len(obs))))
            x = np.r_[obs,base,signed]
            for m in METHODS:
                labels[m][j,r] = last_label(m,ctx,ids,x,histories,data.day[r],blocked)
    menus = {"free":whole}
    cells = {}
    reference = pd.read_csv(folder/"metrics.csv").query("world==@world and stage==@stage and method=='guard'").set_index("end")
    for m,table in labels.items():
        menus[m] = menu[table[prefixes//3,rows],rows]
        action = table[actual//3,rows]
        cells[m] = data,menu,{"replan":action},None
        if m=="inherited":
            np.testing.assert_array_equal(actual,action)
            for v in rp.metrics(data,data.delta[menu[action,rows],rows],{}):
                keys = ["saving","nh","do","mean_nh"]
                np.testing.assert_allclose([v[k] for k in keys],reference.loc[v["end"],keys].to_numpy(float),rtol=0,atol=1e-8)
        if m=="nh" and seed==10 and world=="raw":
            control = pair.Control("guard")
            def policy(h,c,slot,ids,preferred,x,date,blocked):
                if slot!=2:
                    return control(h,c,slot,ids,preferred,x,date,blocked)
                return last_label(m,c,ids,x,h,date,blocked),0,None
            _,_,verified,_ = rp.evaluate(root,seed,stage,world,study,histories,policy)
            np.testing.assert_array_equal(verified["replan"],action)
    return case,menus,cells


def run(root,seed):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    histories = [rp.history(root,seed,w,False) for w in rp.WORLDS]
    bounds,metrics = [],[]
    previous = pd.read_csv(HERE.parent/"e551"/"bounds.csv").query("seed==@seed and group=='cross' and tail=='free'").set_index("stage")
    for stage in ("fit","check"):
        items = [setup(root,study,seed,stage,w,histories) for w in rp.WORLDS]
        cases,menus,controls = zip(*items)
        for key in ("free",*METHODS):
            arrays = [v[key] for v in menus]
            ids = range(len(arrays[0]))
            value,_ = rp.first.space.selection.evaluate(cases,arrays,ids,True)
            separate = [rp.first.space.independent(c,m,ids) for c,m in zip(cases,arrays)]
            ceiling = min(v for v,_ in separate)
            if np.isfinite(ceiling):
                routes = np.stack([r for _,r in separate],axis=1)
                np.testing.assert_allclose(rp.first.bound.audit([(c,) for c in cases],routes,False),ceiling,rtol=0,atol=2e-7)
            assert value<=ceiling+2e-7
            if key=="free":
                limit = ceiling
                assert (value>=.5-1e-8)==previous.loc[stage,"half"]
                assert (ceiling>=.5-1e-8)==previous.loc[stage,"independent_half"]
            else:
                assert ceiling<=limit+2e-7
            for scope,v in (("shared",value),("independent",ceiling)):
                bounds.append(dict(seed=seed,stage=stage,method=key,scope=scope,water=np.isfinite(v),
                                   half=v>=.5-1e-8,saving=v if np.isfinite(v) else np.nan))
            if key=="free":
                continue
            cells = [v[key] for v in controls]
            random,_ = rp.matched(cells)
            for w,(d,menu,plans,_),expected in zip(rp.WORLDS,cells,random):
                rows = np.arange(len(d.day))
                for name,cost in ((key,d.delta[menu[plans["replan"],rows],rows]),(key+"_matched",expected)):
                    metrics.extend(rp.metrics(d,cost,dict(seed=seed,stage=stage,world=w,method=name)))
        print(seed,stage,"fixed terminal rules, supplied volumes and bounds verified",flush=True)
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    for name,records in (("metrics",metrics),("bounds",bounds)):
        pd.DataFrame(records).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("metrics","bounds"):
            table = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            table.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
