"""Propose one previously unoffered continuation from completed sensor neighbors."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e601 import augmented as aug
from e603 import portfolio
from e438.certificate import physical

part = portfolio.part
REF = portfolio.NAMES.index("natural")
DRAWS = 8


def memory(root):
    frames,costs,bases = [],[],[]
    for seed in range(10,15):
        for frame,cost,base in aug.bank(root,seed)["balanced"]:
            use = frame.parent.notna().to_numpy()
            frames.append(frame.loc[use,["world","day","parent",*part.FIELDS]])
            costs.append(cost[use])
            bases.append(base[use])
    data = pd.concat(frames,ignore_index=True)
    cost,base = np.concatenate(costs),np.concatenate(bases)
    x = data[part.FIELDS].to_numpy(float)
    dates = data.day.to_numpy(dtype="datetime64[D]")
    @lru_cache(None)
    def history(cutoff,parent):
        use = (dates+1<cutoff) & (data.parent.to_numpy()==parent)
        if not use.any():
            return None
        scale = x[use].std(axis=0)
        worlds = []
        for world in ("raw","refit"):
            ix = np.flatnonzero(use & (data.world.to_numpy()==world))
            days = np.unique(dates[ix])
            if len(days)<2:
                return None
            worlds.append([(day,ix[dates[ix]==day]) for day in days])
        return scale,worlds
    def predict(cutoff,parent,query,*,neighborhood_stat=None,return_costs=False):
        h = history(cutoff,parent)
        if h is None:
            if return_costs:
                return None,None,[]
            return (None,[]) if neighborhood_stat is None else (None,[],[])
        scale,worlds=h
        estimates,neighbors,statistics,volumes=[],[],[],[]
        for units in worlds:
            ranked=[]
            for day,ix in units:
                valid = scale>0
                dist = np.sum(((x[ix][:,valid]-query[valid])/scale[valid])**2,axis=1)
                ranked.append((dist.min(),day,ix[dist==dist.min()]))
            ranked.sort(key=lambda u:(u[0],u[1]))
            nearest=ranked[:int(np.ceil(np.sqrt(len(ranked))))]
            if neighborhood_stat is not None:
                statistics.append(np.mean([neighborhood_stat(cost[ix]) for _,_,ix in nearest],axis=0))
            delta=np.mean([cost[ix].mean(axis=0) for _,_,ix in nearest],axis=0)
            volume=np.mean([base[ix].mean(axis=0) for _,_,ix in nearest],axis=0)
            delta[...,0]*=100/volume
            estimates.append(delta)
            volumes.append(volume)
            neighbors.append("|".join(str(day) for _,day,_ in nearest))
        if return_costs:
            return np.stack(estimates),np.stack(volumes),neighbors
        norm=(np.concatenate(estimates,axis=1)-part.LIMIT)/part.late.tree.SCALE
        violation,air=part.late.tree.direct.scores(norm)
        result=list(zip(violation,air)),neighbors
        return result if neighborhood_stat is None else (*result,statistics)
    return predict


def choices(frame,offers,predict,rng):
    natural=offers[:,REF]
    candidate=natural.copy()
    chosen=natural.copy()
    random_proposals=np.tile(natural[:,None],(1,DRAWS))
    probability={m:np.eye(9)[natural] for m in ("natural","neighbor","random_gate","random_matched")}
    logs=[]
    for r,row in frame.dropna(subset=["program"]).iterrows():
        date=frame.day.min() if row.stage=="check" else row.day
        cutoff=part.late.gate.monday(np.datetime64(date,"D"))
        scores,days=predict(cutoff,int(row.parent),row[part.FIELDS].to_numpy(float))
        programs=part.late.options(np.array([int(row.program)]))[0]
        menu=np.flatnonzero(~np.isin(programs,programs[offers[r]]))
        # Each remaining nominal program occurs once because the keep program was offered.
        assert len(np.unique(programs[menu]))==len(menu)
        old=natural[r]
        eligible=scores is not None and len(menu)>0
        accepted=[]
        if eligible:
            best=min(menu,key=lambda m:(scores[m],m))
            candidate[r]=best
            adopted=scores[best]<scores[old]
            chosen[r]=best if adopted else old
            accepted=[j if scores[j]<scores[old] else old for j in menu]
            matched=menu if adopted else np.full(len(menu),old)
            for name,labels in (("random_gate",accepted),("random_matched",matched)):
                probability[name][r]=np.bincount(labels,minlength=9)/len(menu)
            random_proposals[r]=rng.choice(menu,size=DRAWS)
        probability["neighbor"][r]=np.eye(9)[chosen[r]]
        logs.append(dict(seed=int(row.seed),stage=row.stage,world=row.world,day=row.day,member=row.member,
                         parent=int(row.parent),cutoff=str(cutoff),donors_raw=days[0] if days else "",
                         donors_refit=days[1] if days else "",eligible=eligible,natural=old,
                         candidate=candidate[r],chosen=chosen[r],menu="|".join(map(str,menu)),
                         random_gate_actions="|".join(map(str,accepted)),
                         random_candidates="|".join(map(str,random_proposals[r])),
                         old_violation=scores[old][0] if eligible else np.nan,
                         new_violation=scores[candidate[r]][0] if eligible else np.nan,
                         old_air=scores[old][1] if eligible else np.nan,
                         new_air=scores[candidate[r]][1] if eligible else np.nan))
    return probability,candidate,random_proposals,logs


def evaluate(case,probability,key):
    day,_,routes,paths,off=case
    rr=np.arange(len(day))
    rows=[]
    for end in (95,120,191):
        absolute=physical(paths[:,:,:end])[routes.T,rr[:,None]]
        base=physical(off[:,:end]).mean(axis=0)
        for method,p in probability.items():
            np.testing.assert_allclose(p.sum(axis=1),1.,atol=1e-12,rtol=0)
            diff=(p[...,None]*absolute).sum(axis=1).mean(axis=0)-base
            saving=-100*diff[0]/base[0]
            water=(diff[1:]<=part.LIMIT[1:]+1e-9).all()
            rows.append(dict(**key,method=method,end=end,saving=saving,water=water,half=water and saving>=.5-1e-9,
                             **dict(zip(("air","nh","do","mean_nh"),diff))))
    return rows


def feasible(cost,allowed):
    base=allowed.argmax(axis=1)
    ids=np.where(allowed,np.arange(9)[None,:],base[:,None])
    restricted=cost[np.arange(len(cost))[:,None],ids]
    selected,_=portfolio.support.minimum(restricted,np.zeros(allowed.shape,bool),np.ones(len(cost),bool))
    if selected is None:
        return None
    return ids[np.arange(len(cost)),selected]


def run(root,pilot):
    predict=memory(root)
    logs,results,bounds,witness=[],[],[],[]
    reference=part.read(aug.HERE/"metrics.csv").query("method=='natural'")
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,offers=portfolio.policy_bank(root,seed,stage)
            frame=frame.assign(seed=seed)
            rng=np.random.default_rng([605,seed,int(stage=="check")])
            probabilities,candidate,random,records=choices(frame,offers,predict,rng)
            rr=np.arange(len(frame))
            active=frame.program.notna().to_numpy()
            traces=[]
            for world,case in zip(("raw","refit"),cases):
                mask=frame.world==world
                rows=evaluate(case,{m:p[mask] for m,p in probabilities.items()},dict(seed=seed,stage=stage,world=world))
                for row in rows:
                    if row["method"]=="natural":
                        end=row["end"]
                        ref=reference.query("seed==@seed and stage==@stage and world==@world and end==@end").iloc[0]
                        fields=["saving","nh","air","do","mean_nh"]
                        np.testing.assert_allclose([row[k] for k in fields],ref[fields].to_numpy(float),rtol=0,atol=1e-8)
                results.extend(rows)
                day,_,routes,paths,_=case
                traces.extend(paths[routes.T,np.arange(len(day))[:,None],:,0])
            for row,r in zip(records,rr[active],strict=True):
                flow=traces[r]
                row["novel_flow"]=bool((flow[offers[r]]!=flow[candidate[r]]).any(axis=1).all())
                row["changed_flow"]=bool((flow[row["chosen"]]!=flow[row["natural"]]).any())
            logs.extend(records)
            for horizon in ("original","long"):
                cost=portfolio.support.shared.effects(cases,horizon)
                for anchor,initial in (("panel",offers),("natural",offers[:,[REF]])):
                    base=np.zeros((len(frame),9),bool)
                    base[rr[:,None],initial]=True
                    for n,extra in enumerate([None,candidate,*random.T]):
                        allowed=base.copy()
                        if extra is not None:
                            allowed[rr,extra]=True
                        selected=feasible(cost,allowed)
                        key=dict(seed=seed,stage=stage,horizon=horizon,anchor=anchor,proposal=n-2)
                        bounds.append(dict(**key,feasible=selected is not None))
                        if selected is not None:
                            rules=np.column_stack([-np.ones(len(rr)),np.zeros(len(rr)),selected,selected])
                            metrics,_=part.audit(frame,cases,rules,horizon,key)
                            witness.extend(metrics)
            print(seed,stage,len(records),flush=True)
            if pilot:
                baseline=part.read(HERE.parent/"e604"/"bounds.csv").query("seed==@seed and stage==@stage")
                for b in bounds:
                    if b["anchor"]=="panel" and b["proposal"]==-2:
                        assert b["feasible"]==(baseline[baseline.horizon==b["horizon"]].minimum.iloc[0]==0)
                return
    for name,rows in (("decisions",logs),("metrics",results),("bounds",bounds),("witness_metrics",witness)):
        pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
