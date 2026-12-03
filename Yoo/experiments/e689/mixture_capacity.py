"""Certify common episode mixtures over the 960 reachable sensor policies."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e687"))
from sensor_tables import FIELDS,KEY,LIMIT,SCALE,SIZE,branches,native,prior


def solve(matrix):
    n,m = matrix.shape
    solution = linprog(np.r_[np.zeros(m),1.],A_ub=np.c_[matrix,-np.ones(n)],b_ub=np.zeros(n),
                       A_eq=[np.r_[np.ones(m),0.]],b_eq=[1.],bounds=[(0,None)]*m+[(None,None)],
                       method="highs-ds",options={"dual_feasibility_tolerance":1e-9,
                                                 "primal_feasibility_tolerance":1e-9})
    if not solution.success:
        raise RuntimeError(solution.message)
    weights = solution.x[:-1]
    prices = -solution.ineqlin.marginals
    assert min(weights.min(),prices.min())>=-1e-10
    np.testing.assert_allclose([weights.sum(),prices.sum()],[1,1],rtol=0,atol=1e-9)
    upper,lower = (matrix@weights).max(),(prices@matrix).min()
    assert lower<=upper+1e-8 and upper-lower<1e-7
    return weights,prices,upper,lower


def payoff(root):
    bank,_,_ = prior.nearby.load(root)
    x,_ = native(root,bank)
    arms = branches(x)
    old = pd.read_csv(HERE.parent/"e683/decisions.csv").query("mode=='requested'").set_index(KEY)
    arms[old.loc[pd.MultiIndex.from_frame(bank.frame[KEY]),"step"].to_numpy()<0] = 0
    rows,raw = [],[]
    for (seed,stage,world),rr in bank.frame.groupby(["seed","stage","world"]).indices.items():
        values = bank.delta[rr[:,None],arms[rr]].mean(axis=0)
        values[...,0] *= 100/bank.base[rr,:,0].mean(axis=0)
        raw.extend(values.reshape(len(SIZE),8).T)
        rows.extend(dict(seed=seed,stage=stage,world=world,end=end,field=field,
                         limit=LIMIT[j],scale=SCALE[j])
                    for end in prior.nearby.ENDS for j,field in enumerate(FIELDS))
    return pd.DataFrame(rows),np.stack(raw)


def run(root,pilot):
    index,raw = payoff(root)
    norm = (raw-index.limit.to_numpy()[:,None])/index.scale.to_numpy()[:,None]
    single = pd.read_csv(HERE.parent/"e688/static_capacity.csv").set_index(["seed","stage"])
    seeds = (11,) if pilot else range(10,15)
    results,witness,certs = [],[],[]
    for size in range(1,len(seeds)+1):
        for group in combinations(seeds,size):
            for scope in ("fit","check","both"):
                mask = index.seed.isin(group) & ((index.stage==scope)|(scope=="both"))
                matrix = norm[mask]
                ok = (matrix<=1e-9).all(axis=0)
                if size==1 and scope!="both":
                    assert ok.sum()==single.loc[(group[0],scope),"passing"]
                weights,dual,hi,lo = solve(matrix)
                result = "yes" if hi<=1e-8 else "no" if lo>1e-8 else "uncertain"
                assert not ok.any() or result=="yes"
                info = dict(size=size,seeds="|".join(map(str,group)),scope=scope)
                results.append(info|dict(single=int(ok.sum()),mixture=result,upper=hi,lower=lo))
                for k in np.flatnonzero(weights>0):
                    witness.append(info|dict(rule=k,weight=weights[k]))
                values = raw[mask]@weights
                if result=="yes":
                    assert ((values-index.limit[mask])/index.scale[mask]<=1e-8).all()
                certs.append(index.loc[mask].assign(**info,expected=values,dual=dual))
    result = pd.DataFrame(results)
    print(result.groupby(["scope","size","mixture"]).size().to_string())
    if not pilot:
        result.to_csv(HERE/"bounds.csv",index=False)
        pd.DataFrame(witness).to_csv(HERE/"weights.csv",index=False)
        pd.concat(certs).to_csv(HERE/"certificates.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    run(args.root,args.pilot)
