"""Compute deterministic and convexified first-action opportunity with causal downstream rules."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e667"))
from episode_history import BITS,ENDS,FIELDS,build,states,policy,choose
from first_tables import solve

MENUS = {"first":(False,False),"first_second":(True,False),"first_last":(False,True),"all":(True,True)}


def programs(b):
    rules = pd.read_csv(HERE.parent/"e667/rules.csv",dtype={"early":str}).query("mode=='base'").set_index("cutoff")
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded'").groupby(["cutoff","minute"])
    ref = pd.read_csv(HERE.parent/"e667/decisions.csv").query("mode=='base'").set_index(policy.KEY+policy.ID)
    dates = pd.to_datetime(b.frame.day)
    cutoffs = dates.where(b.frame.stage.eq("fit"),dates[b.frame.stage.eq("check")].min()).dt.to_period("W-SUN").dt.start_time
    menus = {name:np.zeros((len(dates),3*(2**sum(free))),int) for name,free in MENUS.items()}
    for cutoff,rows in b.frame.groupby(cutoffs).indices.items():
        date = str(cutoff.date())
        train = np.flatnonzero(b.frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<cutoff))
        x,y,flags,clock,ready = states(b,centers,date,train)
        rule = rules.loc[date]
        _,_,baseline = choose(b,rows,x,y,np.zeros(len(dates),bool),(-1,[int(v) for v in rule.early],int(rule.second),int(rule["last"])))
        ix = pd.MultiIndex.from_frame(b.frame.iloc[rows][policy.KEY+policy.ID])
        np.testing.assert_array_equal(baseline,ref.loc[ix,"arm"].to_numpy())
        for name,(free_second,free_last) in MENUS.items():
            options = product(range(3),range(2) if free_second else [None],range(2) if free_last else [None])
            for k,(parent,bit,correct) in enumerate(options):
                second = BITS[int(rule.second),y[rows,parent]] if bit is None else bit
                branch = 2*parent+second
                tail = BITS[int(rule["last"]),b.final[rows,branch]] if correct is None else correct
                menus[name][rows,k] = 2*branch+tail
        np.testing.assert_array_equal(menus["first"][rows,baseline//4],baseline)
    return menus


def lottery(cost):
    n,k,h = cost.shape
    scale = np.tile(policy.SCALE,h//4)
    limit = np.tile(policy.LIMIT,h//4)/scale
    matrix = cost/scale
    a = matrix.reshape(-1,h).T
    groups = kron(eye(n),np.ones((1,k)),format="csr")
    from scipy.sparse import hstack
    result = linprog(np.r_[np.zeros(n*k),1.],A_ub=np.c_[a,-np.ones(h)],b_ub=limit,
                     A_eq=hstack([groups,csr_matrix((n,1))]),b_eq=np.ones(n),
                     bounds=[(0,None)]*(n*k)+[(None,None)],method="highs-ds",
                     options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    assert result.success,result.message
    probs = result.x[:-1].reshape(n,k)
    dual = -result.ineqlin.marginals
    assert min(probs.min(),dual.min())>=-1e-8
    np.testing.assert_allclose(probs.sum(axis=1),1,atol=1e-8,rtol=0)
    np.testing.assert_allclose(dual.sum(),1,atol=1e-8,rtol=0)
    hi = ((probs[:,:,None]*matrix).sum(axis=(0,1))-limit).max()
    lo = (matrix@dual).min(axis=1).sum()-limit@dual
    np.testing.assert_allclose([hi,lo],result.fun,atol=1e-7,rtol=0)
    assert hi<=1e-8 or lo>1e-8
    return probs,dual,hi,lo


def run(root,pilot):
    b = build(root)
    menus = programs(b)
    grouped = b.frame.groupby(policy.KEY).indices
    cert,weights,witness,metric = [],[],[],[]
    for seed in ([11] if pilot else range(10,15)):
        for stage in ("fit","check"):
            for name,menu in menus.items():
                blocks = {}
                for world in ("raw","refit"):
                    rows = grouped[seed,stage,world]
                    delta = b.delta[rows[:,None],menu[rows]].copy()/len(rows)
                    delta[...,0] *= 100/b.base[rows,:,0].mean(axis=0)
                    blocks[world] = delta.reshape(*menu[rows].shape,-1)
                for scope,worlds in (("raw",["raw"]),("refit",["refit"]),("paired",["raw","refit"])):
                    if scope=="paired":
                        np.testing.assert_array_equal(b.frame.iloc[grouped[seed,stage,"raw"]][policy.ID],
                                                      b.frame.iloc[grouped[seed,stage,"refit"]][policy.ID])
                    cost = np.concatenate([blocks[w] for w in worlds],axis=2)
                    picks = solve(cost)
                    p,q,hi,lo = lottery(cost)
                    tag = dict(seed=seed,stage=stage,menu=name,scope=scope)
                    cert.append(tag|dict(integer=picks is not None,fractional=hi<=1e-8,upper=hi,lower=lo))
                    assert picks is None or hi<=1e-8
                    for j,v in enumerate(q):
                        weights.append(tag|dict(world=worlds[j//8],end=ENDS[(j%8)//4],field=FIELDS[j%4],dual=v))
                    for world in worlds:
                        r = grouped[seed,stage,world]
                        chosen = menu[r]
                        for j,(d,m) in enumerate(b.frame.iloc[r][policy.ID].itertuples(index=False,name=None)):
                            for a in np.flatnonzero((p[j]>0)|(np.arange(p.shape[1])==(picks[j] if picks is not None else -1))):
                                witness.append(tag|dict(world=world,day=d,member=m,rank=a,arm=chosen[j,a],prob=p[j,a],
                                                        integer=bool(picks is not None and a==picks[j])))
                        for kind,prob in (("fractional",p),("integer",None if picks is None else np.eye(p.shape[1])[picks])):
                            if prob is None:
                                continue
                            diff = (b.delta[r[:,None],chosen]*prob[:,:,None,None]).sum(axis=1).mean(axis=0)
                            for j,end in enumerate(ENDS):
                                saved = -100*diff[j,0]/b.base[r,j,0].mean()
                                ok = saved>=.5-1e-8 and (diff[j,1:]<=policy.LIMIT[1:]+1e-8).all()
                                if kind=="integer" or hi<=1e-8:
                                    assert ok
                                metric.append(tag|dict(world=world,kind=kind,end=end,saving=saved,half=ok)|dict(zip(FIELDS,diff[j])))
    table = pd.DataFrame(cert)
    records = []
    for k in ("integer","fractional"):
        a = table.pivot(index=["menu","seed","stage"],columns="scope",values=k)
        a["free"] = a.raw & a.refit
        assert (a.paired<=a.free).all()
        by = a[["paired","free"]].stack().unstack("stage")
        by["both"] = by.all(axis=1)
        records.append(by.reset_index().assign(kind=k))
    result = pd.concat(records)
    print(result.groupby(["menu","scope","kind"])[["fit","check","both"]].sum().to_string(),flush=True)
    if not pilot:
        for name,obj in (("bounds",table),("by_seed",result),("dual",weights),("choices",witness),("metrics",metric)):
            pd.DataFrame(obj).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(a.root,a.pilot)
