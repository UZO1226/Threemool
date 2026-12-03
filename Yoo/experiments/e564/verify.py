"""Check the one-pair prohibition using physical traces and a convex lower bound."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from dates import HERE, filters, rp
from e438.certificate import LIMIT, SCALE, physical


def verify(root, seed):
    study = rp.first.pi.HistoricalStudy(seed, root/rp.first.PROJECT)
    arrays, feasible = [], None
    with np.load(root/filters.info.PROJECT/f"s{seed}"/"fit.npz") as stored:
        days, members = stored["day"], stored["member"]
        for world_index, world in enumerate(rp.WORLDS):
            case, _, _ = rp.available.add_direction(root, study, seed, "fit", world)
            routes = stored["routes"][world_index, :9].transpose(0,2,1).reshape(27,len(days))
            paths = case[5][routes, np.arange(len(days))]
            for end in (95,120):
                baseline = physical(case[6][:,:end])
                delta = physical(paths[:,:,:end])-baseline
                diff = delta - np.repeat(delta[::3], 3, axis=0)
                water = delta[...,1:] <= np.maximum(np.repeat(delta[::3,...,1:], 3, axis=0), LIMIT[1:])+1e-9
                forbidden = (days=="2021-07-15") & (members==3)
                ok = water.all(axis=2) & (~forbidden | (np.round(100*diff[...,0]/baseline[:,0],10)<=0))
                feasible = ok if feasible is None else feasible & ok
                delta[...,0] *= 100/baseline[:,0].mean()
                arrays.append((delta-LIMIT)/(len(days)*SCALE))
    d = np.concatenate(arrays, axis=2)
    action, row = np.nonzero(feasible)
    matrix = d[action,row]
    n, width = len(days), matrix.shape[1]
    # Maximize the sum of row minima of a normalized nonnegative combination.
    opt = linprog(np.r_[np.zeros(width), -np.ones(n)],
                  A_ub=np.column_stack((-matrix, np.eye(n)[row])), b_ub=np.zeros(len(row)),
                  A_eq=np.r_[np.ones(width), np.zeros(n)][None], b_eq=[1.],
                  bounds=[(0.,1.)]*width + [(None,None)]*n, method="highs")
    assert opt.success, opt.message
    weights = np.maximum(0., opt.x[:width])
    weights /= weights.sum()
    contributions = np.where(feasible, d@weights, np.inf).min(0)
    lower = contributions.sum()
    np.testing.assert_allclose(lower, -opt.fun, atol=1e-7, rtol=0)
    print(seed, "normalized violation lower bound", lower, flush=True)
    return [dict(seed=seed, world=w, end=e, metric=m, weight=float(v), lower=lower)
            for (w,e,m), v in zip(((w,e,m) for w in rp.WORLDS for e in (95,120)
                                    for m in ("air","nh","do","mean_nh")), weights) if v>1e-10]


if __name__=="__main__":
    root = Path(sys.argv[1])
    data = [entry for seed in (10,11) for entry in verify(root,seed)]
    pd.DataFrame(data).to_csv(HERE/"certificate.csv", index=False)
