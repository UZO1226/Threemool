"""Bracket the bottleneck cell's maximum joint air saving under all water constraints."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from observation_bounds import HERE, MODES, groups, policy, response, solve


def run(root):
    key = (11,"fit","refit")
    decisions = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    obs,delta = response.cell(root,key,decisions)
    limits = np.tile(policy.LIMIT,(2,1))
    air = delta[...,0]
    results = []
    for mode in MODES:
        first,second = groups(obs,mode)
        lo = -air.max(axis=1).mean(axis=0).max()-1
        hi = -air.min(axis=1).mean(axis=0).max()+1
        limits[:,0] = -lo
        picked = solve(delta,first,second,limits)
        if picked is None:
            results.append(dict(mode=mode,water=False))
            continue
        limits[:,0] = -hi
        assert solve(delta,first,second,limits) is None
        while hi-lo>.001:
            middle = (lo+hi)/2
            limits[:,0] = -middle
            route = solve(delta,first,second,limits)
            if route is None:
                hi = middle
            else:
                lo,picked = middle,route
        costs = delta[np.arange(len(delta)),picked].mean(axis=0)
        measured = -costs[:,0].max()
        assert lo-1e-8<=measured<hi+1e-8
        assert (costs[:,1:]<=policy.LIMIT[1:]+1e-8).all()
        results.append(dict(mode=mode,water=True,achieved=measured,upper=hi,saving_95=-costs[0,0],saving_120=-costs[1,0]))
    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    table.to_csv(HERE/"margin.csv",index=False)


if __name__=="__main__":
    run(Path(sys.argv[1]))
