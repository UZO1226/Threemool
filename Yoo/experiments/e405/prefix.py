"""Bound later decisions among continuations consistent with every delivered flow so far."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e403"))
import direction as model

capacity = model.capacity


def one_case(paths,neutral,active,starts,reference,seed,stage,world,policy):
    n = len(active)
    rows = np.arange(n)
    ref = paths[reference,rows]
    active_rows = rows[active]
    cost = capacity.contributions(paths,neutral)
    allowed = np.ones((n,len(paths)),bool)
    distinct = np.stack([np.any(paths[a]!=paths[b],axis=(1,2)) for a,b in ((0,1),(0,2),(1,2))],axis=1)
    result,metrics = [],[]
    previous = np.inf
    for extra in range(6):
        if extra:
            t = starts[active]+extra
            same = (paths[:,active_rows,t,0]==ref[active_rows,t,0]).T
            allowed[active_rows] &= same
            for a in range(len(paths)):
                mask = active_rows[allowed[active_rows,a]]
                for i in mask:
                    end = starts[i]+extra+1
                    np.testing.assert_array_equal(paths[a,i,:end],ref[i,:end])
        assert np.all(allowed[rows,reference])
        idx = np.where(allowed,np.arange(len(paths)),reference[:,None])
        feasible = cost[rows[:,None],idx]
        _,score,pick = capacity.optimize(feasible)
        value = -np.inf if score is None else score
        assert value<=previous+1e-7
        previous = value
        eligible_pairs = np.stack([allowed[:,a]&allowed[:,b] for a,b in ((0,1),(0,2),(1,2))],axis=1)
        movable = np.any(eligible_pairs&distinct,axis=1)
        assert not movable[~active].any()
        key = dict(seed=seed,stage=stage,world=world,policy=policy,extra=extra)
        result.append(dict(**key,active=active.sum(),distinct_future=movable.sum(),worst_pct=score,
                           half=score is not None and score>=.5-1e-8))
        if extra==5:
            assert not movable.any()
            diff = cost[rows,reference].sum(0)
            safe = (diff[:,1:]<=capacity.LIMIT[1:]+1e-8).all()
            assert safe==(score is not None)
            if safe:
                np.testing.assert_allclose(-diff[:,0].max(),score,atol=1e-7,rtol=0)
        if pick is None:
            continue
        chosen = idx[rows,pick]
        assert np.all(allowed[rows,chosen])
        selected = paths[chosen,rows]
        pcts = []
        for end in capacity.ENDS:
            base = capacity.report.physical(neutral,end).mean(0)
            d = capacity.report.physical(selected,end).mean(0)-base
            pct = -100*d[0]/base[0]
            assert np.all(d[1:]<=capacity.LIMIT[1:]+1e-8)
            pcts.append(pct)
            metrics.append(dict(**key,end=end,saving_pct=pct,**dict(zip(capacity.report.MEASURES,d))))
        np.testing.assert_allclose(min(pcts),score,atol=1e-7,rtol=0)
    return result,metrics


def run(root,seed):
    previous = root/"e404_authority_policy"/f"s{seed}"
    rules = pd.read_csv(previous/"rules.csv").sort_values("cell")
    rule = np.array([model.mag.MENU.index(a) for a in rules.choice])
    edges,_ = model.mag.boundaries(root,seed)
    all_cases,all_metrics = [],[]
    for stage,world in product(("fit","check"),model.pi.WORLDS):
        on,labels,_,paths,neutral = model.mag.read(root,seed,stage,world,edges)
        with np.load(root/model.PROJECT/f"s{seed}"/(stage+"_"+world+".npz")) as f:
            codes = f["code"]
            sign = np.sign(f["delta"]).astype(int)
        np.testing.assert_array_equal(on,codes>0)
        z = labels["magnitude"]+50*(sign+1)
        starts = np.where(on,6*((codes-1)//3)+12,120)
        candidates = paths[model.mag.IDS]
        references = {"cut":np.zeros(len(on),int),"e404":rule[z]}
        if stage=="check":
            with np.load(previous/(world+".npz")) as f:
                np.testing.assert_array_equal(candidates[references["e404"],np.arange(len(on))],f["trace"])
        for policy,reference in references.items():
            records,metrics = one_case(candidates,neutral,on,starts,reference,seed,stage,world,policy)
            all_cases.extend(records)
            all_metrics.extend(metrics)
        np.testing.assert_allclose(all_cases[-12]["worst_pct"],all_cases[-6]["worst_pct"],atol=1e-7,rtol=0)
    out = root/"e405_prefix_bounds"/f"s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    for name,table in (("cases",all_cases),("metrics",all_metrics)):
        pd.DataFrame(table).to_csv(out/(name+".csv"),index=False)
    print(seed,"verified",flush=True)


def summarize(root):
    for name in ("cases","metrics"):
        df = pd.concat([pd.read_csv(root/"e405_prefix_bounds"/f"s{s}"/(name+".csv")) for s in range(10,15)])
        df.to_csv(HERE/(name+".csv"),index=False)
        if name=="cases":
            df.groupby(["seed","policy","extra"]).half.all().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    arg=p.parse_args()
    if arg.seed is None:
        summarize(arg.root)
    else:
        run(arg.root,arg.seed)
