"""Count and locate missing delivered flow sequences required by joint constraints."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e603 import portfolio

part = portfolio.part
support = portfolio.support


def unavailable(frame,cases,offers):
    flags = []
    for world,case in zip(("raw","refit"),cases):
        day,_,routes,paths,_ = case
        local = offers[frame.world==world]
        for r in range(len(day)):
            flow = paths[routes[:,r],r,:,0]
            same = (flow[:,None] == flow[local[r]][None,:]).all(axis=2)
            flags.append(~same.any(axis=1))
    missed = np.asarray(flags)
    assert not missed[np.arange(len(frame))[:,None],offers].any()
    return missed


def solve(cost,missed,exclude=None):
    if exclude is not None:
        cost = cost.copy()
        mask = missed[exclude]
        assert not mask[0]
        cost[exclude,mask] = cost[exclude,0]
        missed = missed.copy()
        missed[exclude] = False
    return support.minimum(cost,missed,np.zeros(len(cost),bool))


def run(root,pilot):
    bounds,required,paths,metrics = [],[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,offers = portfolio.policy_bank(root,seed,stage)
            missed = unavailable(frame,cases,offers)
            for horizon in ("original","long"):
                key = dict(seed=seed,stage=stage,horizon=horizon)
                cost = support.shared.effects(cases,horizon)
                ids,n = solve(cost,missed)
                bounds.append(dict(**key,feasible=ids is not None,minimum=n))
                print(seed,stage,horizon,n,flush=True)
                if ids is None:
                    continue
                outside = missed[np.arange(len(frame)),ids]
                assert outside.sum()==n
                rules = np.column_stack([-np.ones(len(frame)),np.zeros(len(frame)),ids,ids])
                physical,record = part.audit(frame,cases,rules,horizon,key)
                paths.append(record.assign(outside=outside))
                metrics.extend(physical)
                for r in np.flatnonzero(outside):
                    _,alternate = solve(cost,missed,r)
                    assert alternate is None or alternate>=n
                    info = frame.loc[r,portfolio.KEYS+["parent"]].to_dict()
                    required.append(dict(**key,**info,tail=int(ids[r]),minimum_without=alternate,
                                         necessary=alternate is None,necessary_at_minimum=alternate!=n))
        if pilot:
            return
    summary = pd.DataFrame(bounds)
    reference = part.read(portfolio.HERE/"bounds.csv").query("scope=='path'").set_index(["seed","horizon"])
    zero = summary.assign(zero=summary.minimum==0).groupby(["seed","horizon"]).zero.all()
    np.testing.assert_array_equal(zero,reference.loc[zero.index,"feasible"])
    for name,data in (("bounds",summary),("escapes",pd.DataFrame(required)),
                      ("metrics",pd.DataFrame(metrics)),("choices",pd.concat(paths))):
        data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
