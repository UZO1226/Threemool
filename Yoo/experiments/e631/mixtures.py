"""Certify the best common lottery over complete three-decision guarded policies."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e630 import quorum

joint = quorum.joint
COLUMNS = ("air_pct","nh","do","mean_nh")


def build(root):
    bank = joint.load(root)
    check = bank.frame.stage=="check"
    monday = pd.Timestamp(bank.frame.day[check].min()).to_period("W-SUN").start_time
    donors = np.flatnonzero(~check & (pd.to_datetime(bank.frame.day)+pd.Timedelta(days=1)<monday))
    options = [joint.candidates(bank,donors,j) for j in range(3)]
    record = pd.read_csv(quorum.HERE/"ceiling.csv",keep_default_na=False,dtype={"fit_seeds":str,"check_seeds":str})
    groups = bank.frame.groupby(joint.KEY).indices
    volume = {k:bank.base[rows,:,0].mean(axis=0) for k,rows in groups.items()}
    conditions = [(*key,end,field) for key in groups for end in joint.ENDS for field in COLUMNS]
    costs = []
    for i,(choice,_,rank) in enumerate(quorum.routes(bank,np.arange(len(bank.frame)),options)):
        row = record.iloc[i]
        assert choice==(row.a,row.b,row.c)
        blocks = []
        passed = {stage:set(range(10,15)) for stage in ("fit","check")}
        for key,idx in groups.items():
            out = bank.delta[idx,rank[idx]].mean(axis=0)
            out[:,0] *= 100/volume[key]
            blocks.append(out.ravel())
            if (out>joint.LIMIT+1e-9).any():
                passed[key[1]].discard(key[0])
        for stage in passed:
            assert "|".join(map(str,sorted(passed[stage])))==row[stage+"_seeds"]
        costs.append(np.concatenate(blocks))
    index = pd.MultiIndex.from_tuples(conditions,names=[*joint.KEY,"end","field"]).to_frame(index=False)
    scale = index.field.map(dict(zip(COLUMNS,joint.SCALE))).to_numpy()
    limits = index.field.map(dict(zip(COLUMNS,joint.LIMIT))).to_numpy()
    return np.stack(costs,axis=1),index,limits,scale,record


def optimum(payoff):
    # A probability simplex and a free bound on the worst expected constraint violation.
    m,n = payoff.shape
    primal = linprog(np.r_[np.zeros(n),1.],A_ub=np.c_[payoff,-np.ones(m)],b_ub=np.zeros(m),
                     A_eq=[np.r_[np.ones(n),0.]],b_eq=[1.],bounds=[(0,None)]*n+[(None,None)])
    dual = linprog(np.r_[np.zeros(m),-1.],A_ub=np.c_[-payoff.T,np.ones(n)],b_ub=np.zeros(n),
                   A_eq=[np.r_[np.ones(m),0.]],b_eq=[1.],bounds=[(0,None)]*m+[(None,None)])
    assert primal.success and dual.success,(primal.message,dual.message)
    p,q = primal.x[:-1],dual.x[:-1]
    for weights in (p,q):
        assert weights.min()>=-1e-9 and abs(weights.sum()-1)<1e-8
    hi,lo = (payoff@p).max(),(q@payoff).min()
    np.testing.assert_allclose([hi,lo,-dual.fun],primal.fun,atol=1e-7,rtol=0)
    assert lo>1e-8 or hi<1e-8
    return p,q,hi,lo


def run(root,pilot):
    physical,conditions,limits,scale,policies = build(root)
    normalized = (physical-limits[:,None])/scale[:,None]
    bounds,weights,checks = [],[],[]
    seeds = (11,) if pilot else range(10,15)
    for n in range(1,len(seeds)+1):
        for selected in combinations(seeds,n):
            for stage in ("fit","check","joint"):
                use = conditions.seed.isin(selected)
                if stage!="joint":
                    use &= conditions.stage==stage
                A = normalized[use]
                p,q,hi,lo = optimum(A)
                ids = dict(scope=stage,seeds="|".join(map(str,selected)),size=n)
                scores = physical[use]@p
                possible = hi<=1e-8
                if possible:
                    assert (scores<=limits[use]+1e-7).all()
                assert hi<=A.max(axis=0).min()+1e-8
                bounds.append(ids|dict(feasible=possible,upper=hi,lower=lo,support=int((p>0).sum())))
                for i in np.flatnonzero(p>0):
                    choice = policies.iloc[i]
                    weights.append(ids|dict(a=choice.a,b=choice.b,c=choice.c,weight=p[i]))
                detail = conditions[use].copy().assign(**ids,expected=scores,dual=q)
                checks.append(detail)
    table = pd.DataFrame(bounds)
    print(table.groupby(["scope","size"]).feasible.sum().unstack(fill_value=0))
    if not pilot:
        for name,data in (("bounds",table),("weights",weights),("conditions",pd.concat(checks))):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.root,args.pilot)
