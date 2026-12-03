"""Measure follow-up opportunity for each common four-state first-delivery table."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

from all_prefixes import HERE,PROJECT,prev,reached,sources,validate
from e652.repair_bounds import substitute
from e647 import cluster_policy as cluster

policy = reached.policy
ENDS = policy.first.ENDS
FIRST = np.array(list(product(range(3),repeat=4)))
CUTOFF = "2021-07-26"


def load(root,key,inputs):
    day,member,code,current,off,release,known = sources(root,key,inputs)
    path = root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz"
    with np.load(path) as f:
        for col,val in (("day",day),("member",member),("code",code),("current",current)):
            np.testing.assert_array_equal(f[col],val)
        traces = f["traces"]
    validate(release,traces,code,known)
    paths = np.stack([release,traces],axis=1).reshape(12,*off.shape)
    cost = reached.options.first.prefix.step.capacity.contributions(paths,off)
    physical = []
    for end in ENDS:
        base = policy.first.costs(off,end)
        delta = np.stack([policy.first.costs(tr,end)-base for tr in paths],axis=1)
        delta[...,0] *= 100/base[:,0].mean()
        physical.append(delta/len(day))
    np.testing.assert_allclose(cost,np.stack(physical,axis=2),atol=1e-9,rtol=0)
    fork = np.where(code,15+6*((code-1)//3),2)
    rr = np.arange(len(day))
    obs = cluster.sensors(release[0,rr,fork-2],release[0,rr,fork-1])
    return day,member,code,current,obs,off,paths,cost.reshape(len(day),12,8),path


def solve(cost):
    zeros = np.zeros(cost.shape[:2],bool)
    limit = np.tile(policy.LIMIT,cost.shape[-1]//4)
    pick = None
    if (cost.min(axis=1).sum(axis=0)<=limit+1e-9).all():
        uniform = np.flatnonzero((cost.sum(axis=0)<=limit+1e-9).all(axis=1))
        if len(uniform):
            pick = np.full(len(cost),uniform[0])
        else:
            pick,_ = reached.options.first.prefix.omissions.solve(cost,zeros)
    assert (pick is not None)==(substitute(cost,zeros) is not None)
    return pick


def run(root,pilot):
    inputs = reached.logs()
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded' and minute==45 and cutoff==@CUTOFF").sort_values("state")
    coord = np.stack([np.fromstring(v,sep="|") for v in centers.center])
    scale = np.fromstring(centers.scale.iloc[0],sep="|")
    prior = pd.read_csv(HERE.parent/"e665/bounds.csv").query("menu=='crossed'").set_index(["seed","stage","scope"])
    results,solutions,files,activity = [],{},[],[]
    for seed in ([11] if pilot else range(10,15)):
        for stage in ("fit","check"):
            cells = {w:load(root,(seed,stage,w),inputs) for w in ("raw","refit")}
            rr = np.arange(len(cells["raw"][0]))
            states = {}
            for w,(day,member,code,current,obs,off,paths,cost,path) in cells.items():
                np.testing.assert_array_equal(day,cells["raw"][0])
                np.testing.assert_array_equal(member,cells["raw"][1])
                states[w] = np.sum(((obs[:,None]-coord)/scale)**2,axis=2).argmin(axis=1)
                original = inputs[1].get_group((seed,stage,w)).set_index(policy.ID)
                g = original.loc[pd.MultiIndex.from_arrays([day,member],names=policy.ID)]
                guarded_arm = 2*(2*g.parent.to_numpy()+g.bit.to_numpy())+1
                historic = np.concatenate((paths[::2],paths[guarded_arm,rr][None]))
                added = np.stack([~(historic[...,0]==tr[None,...,0]).all(axis=2).any(axis=0) for tr in paths[1::2]])
                activity.append(dict(seed=seed,stage=stage,world=w,active=int((code>0).sum()),
                                     new_paths=int(added.any(axis=0).sum()),new_offers=int(added.sum())))
                files.append(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
            for i in [*range(len(FIRST)),"flow","release_any","crossed_any"]:
                menus = {}
                for w,data in cells.items():
                    if i in ("release_any","crossed_any"):
                        ids = np.arange(0,12,2 if i=="release_any" else 1)
                        menus[w] = np.tile(ids,(len(rr),1))
                    else:
                        p = data[3]//2 if i=="flow" else FIRST[i,states[w]]
                        menus[w] = 4*p[:,None]+np.arange(4)
                name = str(i)
                for scope,worlds in (("raw",["raw"]),("refit",["refit"]),("paired",["raw","refit"])):
                    cost = np.concatenate([cells[w][7][rr[:,None],menus[w]] for w in worlds],axis=2)
                    pick = solve(cost)
                    results.append(dict(seed=seed,stage=stage,scope=scope,rule=name,possible=pick is not None))
                    if i=="flow":
                        ref_scope = "absolute" if scope=="paired" else scope
                        assert (pick is not None)==prior.loc[(seed,stage,ref_scope),"possible"]
                    if pick is None:
                        continue
                    for w in worlds:
                        day,member,_,_,_,off,paths,_,_ = cells[w]
                        arms = menus[w][rr,pick]
                        measures = []
                        for end in ENDS:
                            base = policy.first.costs(off,end).mean(axis=0)
                            delta = policy.first.costs(paths[arms,rr],end).mean(axis=0)-base
                            saving = -100*delta[0]/base[0]
                            assert saving>=.5-1e-8 and (delta[1:]<=policy.LIMIT[1:]+1e-8).all()
                            measures.append(dict(end=end,saving=saving)|dict(zip(policy.first.FIELDS,delta)))
                        solutions[seed,stage,scope,name,w] = (day,member,arms,measures)
    df = pd.DataFrame(results)
    wide = df.pivot(index=["seed","stage","rule"],columns="scope",values="possible")
    wide["free"] = wide.raw & wide.refit
    assert (wide.paired<=wide.free).all()
    by_seed = wide[["free","paired"]].stack().rename("possible").reset_index().pivot(
        index=["seed","rule","scope"],columns="stage",values="possible")
    by_seed["both"] = by_seed.all(axis=1)
    summary,paths,metrics = [],[],[]
    for scope in ("free","paired"):
        for period in ("fit","check","both"):
            s = by_seed.xs(scope,level="scope")[period].unstack("seed")
            family = s.reindex([str(j) for j in range(81)])
            counts = family.sum(axis=1)
            best = counts.idxmax()
            row = dict(scope=scope,period=period,common=int(counts.max()),rule=best,
                       digits="".join(map(str,FIRST[int(best)])),four=int((counts>=4).sum()),
                       seeds="|".join(map(str,family.columns[family.loc[best].astype(bool)])))
            for label,j in (("low","0"),("high","40"),("mid","80"),("flow","flow"),("release_any","release_any"),("crossed_any","crossed_any")):
                row[label] = int(s.loc[j].sum())
            summary.append(row)
            for selected in family.columns[family.loc[best].astype(bool)]:
                for stage in (("fit","check") if period=="both" else (period,)):
                    for w in ("raw","refit"):
                        use = "paired" if scope=="paired" else w
                        day,member,arms,ms = solutions[selected,stage,use,best,w]
                        tag = dict(period=period,scope=scope,seed=selected,stage=stage,world=w,rule=best)
                        paths.extend(tag|dict(day=d,member=m,arm=a) for d,m,a in zip(day,member,arms))
                        metrics.extend(tag|v for v in ms)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    if not pilot:
        for name,items in (("activity",activity),("cells",df),("summary",summary),("by_seed",by_seed.reset_index()),("choices",paths),("metrics",metrics)):
            pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False)
        (HERE/"trajectories.sha256").write_text("\n".join(files)+"\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(a.root,a.pilot)
