"""Replace terminal cost components on matched earlier branches of two process models."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e556 import terminal
from e559 import domain

rp = terminal.rp
pair = terminal.pair
PROJECT = "e560_terminal_cost_information"
METHODS = ("predicted","air","water","exact","own")


def prepare(root,study,seed,stage,world,predictor):
    case,menu,_ = rp.available.add_direction(root,study,seed,stage,world)
    paths = terminal.exceptions.sources(case,menu,seed,stage,world)
    d = rp.summarize(*case[:3],case[5],case[6])
    rows = np.arange(len(d.day))
    base = paths["old"]
    first_flow = d.flow[0,menu[base,rows],rows]
    arms = [np.where(d.flow[0,menu[paths[k],rows],rows]!=first_flow,paths[k],base)//9 for k in ("old","new","cross")]
    evidence = pd.read_csv(domain.HERE/"decisions.csv")
    ref = evidence.query("seed==@seed and stage==@stage and world==@world and inputs=='sensor' and method=='last'")
    ref = ref.set_index(["day","member"]).reindex(list(zip(case[0],case[1])),fill_value=0)
    actual = ref.at60.to_numpy(int)
    np.testing.assert_array_equal(actual//9,arms[0])
    np.testing.assert_array_equal(actual%3,0)
    prefix = np.vstack([*[9*a+3*i for a in arms for i in range(3)],actual])
    routes = menu[prefix[:,:,None]+np.arange(3),rows[None,:,None]]
    free = routes[:-1].transpose(0,2,1).reshape(27,len(rows))
    np.testing.assert_array_equal(free,terminal.exceptions.limited(case,menu,paths,("old","new","cross"),"free")[:27])
    truth = d.delta[routes,rows[None,:,None]]
    pred = np.zeros((*prefix.shape,2,3,2,4))
    volume = np.ones((*prefix.shape,2,2))
    day,_,code,_,state,_,_ = rp.first.dose.program(root,f"s{seed}",stage,world)
    with np.load(root/"e541_feedback_magnitude"/f"s{seed}"/f"{stage}_{world}_full.npz") as f:
        np.testing.assert_array_equal(f["day"],day)
        audit = f["audit"]
    dates = np.unique(d.day)
    blocked = np.unique(np.r_[dates-1,dates,dates+1])
    for r in rows:
        if not state["neighbors"][r]:
            np.testing.assert_array_equal(routes[:,r],np.broadcast_to(routes[0,r,0],routes[:,r].shape))
            continue
        ctx = tuple(int(state[k][r]) for k in ("parent","at45","rule60","rule75"))
        ctx = (ctx[0],ctx[1]%4,*ctx[2:])
        t = 15+6*((code[r]-1)//3)
        baseline,goal,candidate = audit[r,t]
        wanted = rp.first.pi.limits(baseline,goal,"both")
        signed = candidate-baseline if rp.first.pi.inside(candidate-baseline,wanted-baseline) else 0.
        for p in np.unique(prefix[:,r]):
            ids = np.arange(p,p+3)
            x = d.features[2,menu[p,r],r]
            np.testing.assert_array_equal(d.features[2,menu[ids,r],r],np.broadcast_to(x,(3,len(x))))
            costs,_,_,vol,_ = predictor.predict(ctx,2,ids,0,np.r_[x,baseline,signed],d.day[r],blocked)
            same = prefix[:,r]==p
            pred[same,r] = costs
            volume[same,r] = vol
    return case,d,routes,truth,pred,volume,ref.replan.to_numpy(int)%3


def bound(cases,arrays):
    ids = range(len(arrays[0]))
    shared,_ = rp.first.space.selection.evaluate(cases,arrays,ids,True)
    separate = [rp.first.space.independent(c,a,ids) for c,a in zip(cases,arrays)]
    limit = min(v for v,_ in separate)
    if np.isfinite(limit):
        routes = np.stack([r for _,r in separate],axis=1)
        np.testing.assert_allclose(rp.first.bound.audit([(c,) for c in cases],routes,False),limit,rtol=0,atol=2e-7)
    assert shared<=limit+2e-7
    return shared,limit


def run(root,seed):
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    predictor = domain.Sensor([rp.history(root,seed,w,False) for w in rp.WORLDS])
    ref = pd.read_csv(terminal.HERE/"bounds.csv").query("seed==@seed and method=='free'").set_index(["stage","scope"])
    ref_live = pd.read_csv(domain.HERE/"metrics.csv").query("seed==@seed and inputs=='sensor' and method=='last'").set_index(["stage","world","end"])
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    bounds,metrics = [],[]
    for stage in ("fit","check"):
        items = [prepare(root,study,seed,stage,w,predictor) for w in rp.WORLDS]
        cases,data,routes,truth,pred,volume,expected = zip(*items)
        for i in range(3):
            np.testing.assert_array_equal(cases[0][i],cases[1][i])
        truth = np.stack(truth,axis=2)
        n = len(data[0].day)
        rr = np.arange(n)
        ss = np.arange(10)[:,None]
        np.savez_compressed(dest/f"{stage}.npz",day=cases[0][0],member=cases[0][1],
                            routes=np.stack(routes),truth=truth,volume=np.stack(volume),pred=np.stack(pred))
        for method in ("free",*METHODS):
            arrays = []
            for w in range(2):
                if method=="free":
                    arrays.append(routes[w][:-1].transpose(0,2,1).reshape(27,n))
                    continue
                labels = np.zeros((10,n),int)
                for j,r in np.ndindex(labels.shape):
                    cost = pred[w][j,r].copy()
                    real = truth[j,r]
                    if method in ("air","exact","own"):
                        cost[...,0] = real[...,0]
                    if method in ("water","exact","own"):
                        cost[...,1:] = real[...,1:]
                    use = [w] if method=="own" else [0,1]
                    labels[j,r] = pair.choose_direction(cost[use],volume[w][j,r,use],0,"guard")
                if method=="predicted":
                    np.testing.assert_array_equal(labels[-1],expected[w])
                selected = routes[w][ss,rr,labels]
                arrays.append(selected[:-1])
                cost = data[w].delta[selected[-1],rr]
                for row in rp.metrics(data[w],cost,dict(seed=seed,stage=stage,world=rp.WORLDS[w],method=method)):
                    if method=="predicted":
                        fields = ["saving","nh","do","mean_nh"]
                        refrow = ref_live.loc[stage,rp.WORLDS[w],row["end"]]
                        np.testing.assert_allclose([row[k] for k in fields],refrow[fields].to_numpy(float),rtol=0,atol=1e-8)
                    metrics.append(row)
            values = bound(cases,arrays)
            for scope,v in zip(("shared","independent"),values):
                if method=="free":
                    baseline = ref.loc[stage,scope]
                    assert np.isfinite(v)==baseline.water
                    if np.isfinite(v):
                        np.testing.assert_allclose(v,baseline.saving,atol=2e-7,rtol=0)
                bounds.append(dict(seed=seed,stage=stage,method=method,scope=scope,water=np.isfinite(v),
                                   saving=v if np.isfinite(v) else np.nan,half=v>=.5-1e-8))
        print(seed,stage,"original commands, free bound, and endpoint integrals verified",flush=True)
    for name,rows in (("bounds",bounds),("metrics",metrics)):
        pd.DataFrame(rows).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("bounds","metrics"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="bounds":
                d.pivot(index=["scope","method","seed"],columns="stage",values="half").to_csv(HERE/"by_seed.csv")
