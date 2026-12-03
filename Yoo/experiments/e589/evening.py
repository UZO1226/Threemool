"""Bound achievable whole-period savings across the original and extended endpoints."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e585 import period
from e588 import extend

MODES = ("original", "long", "fixed_denominator", "zero_tail")


def scenarios(mode):
    return (95,120) if mode == "original" else (95,120,191)


def adjusted(outcome, base, short, short_base, mode, end):
    delta = outcome.copy()
    denominator = base
    if end == 191 and mode == "fixed_denominator":
        denominator = short_base
    if end == 191 and mode == "zero_tail":
        delta = short.copy()
        delta[...,3] *= 120/191
    return delta, denominator


def effects(case, mode):
    day, _, routes, paths, neutral = case
    rr = np.arange(len(day))
    parts = {}
    for end in (95,120,191):
        off = extend.priced.past.budget.physical(neutral[:,:end])
        delta = extend.priced.past.budget.physical(paths[:,:,:end])[routes,rr]-off
        parts[end] = delta, off[:,0].mean()
    tables = []
    for end in scenarios(mode):
        delta, base = adjusted(*parts[end], *parts[120], mode, end)
        delta[...,0] *= 100/base
        tables.append(delta/len(rr))
    return np.stack(tables,axis=2).swapaxes(0,1)


def audit(cases, ids, mode, common):
    records = []
    for world, (day, _, routes, paths, neutral) in zip(extend.pi.WORLDS, cases):
        rr = np.arange(len(day))
        trace = paths[routes[ids,rr],rr]
        short_base = extend.integrate(neutral,120)
        short = extend.integrate(trace,120)-short_base
        for end in scenarios(mode):
            off = extend.integrate(neutral,end)
            raw = extend.integrate(trace,end)-off
            delta, base = adjusted(raw,off[0],short,short_base[0],mode,end)
            saving = -100*delta[0]/base
            safe = (delta[1:] <= np.array([0.,0.,.05])+1e-9).all()
            records.append(dict(**common,world=world,end=end,saving=saving,water=safe,
                                half=safe and saving>=.5-1e-9,**dict(zip(("air","nh","do","mean_nh"),delta))))
    return records


def run(root, seed, pilot):
    reference = pd.read_csv(period.HERE/"bounds.csv").query("seed==@seed and source=='target' and mode=='free'").set_index("stage")
    choices = pd.read_csv(period.HERE/"choices.csv").query("seed==@seed and source=='target' and mode=='free'")
    summaries, physical, witness = [], [], []
    for stage in ("fit","check"):
        cases = [extend.load(root,seed,stage,world) for world in extend.pi.WORLDS]
        for i in (0,1):
            np.testing.assert_array_equal(cases[0][i], cases[1][i])
        day,member=cases[0][:2]
        old=choices[choices.stage==stage]
        if len(old):
            prior=old.set_index(["day","member"]).loc[list(zip(day,member)),"program"].to_numpy()
            rec=audit(cases,prior,"long",dict(seed=seed,stage=stage,mode="frozen"))
            physical.extend(rec)
            summaries.append(dict(seed=seed,stage=stage,mode="frozen",water=all(v["water"] for v in rec),
                                  half=all(v["half"] for v in rec),saving=min(v["saving"] for v in rec)))
        prior_best = None
        for mode in MODES:
            table=np.concatenate([effects(c,mode) for c in cases],axis=2)
            ids,best=period.optimize(table,np.ones(table.shape[:2],bool))
            key=dict(seed=seed,stage=stage,mode=mode)
            if mode=="original":
                prior_best=best
                assert (ids is not None)==reference.loc[stage,"water"]
                if ids is not None:
                    np.testing.assert_allclose(best,reference.loc[stage,"saving"],atol=2e-7,rtol=0)
            assert best<=prior_best+2e-7
            if ids is not None:
                rec=audit(cases,ids,mode,key)
                assert all(v["water"] for v in rec)
                np.testing.assert_allclose(min(v["saving"] for v in rec),best,rtol=0,atol=2e-7)
                physical.extend(rec)
                witness.extend(dict(**key,day=d,member=m,program=p) for d,m,p in zip(day,member,ids))
            summaries.append(dict(**key,water=ids is not None,half=best>=.5-1e-8,saving=best if ids is not None else np.nan))
        if pilot:
            return
    dest=root/"e589_evening_bound"/f"s{seed}"
    dest.mkdir(exist_ok=True,parents=True)
    for name,rows in (("bounds",summaries),("metrics",physical),("choices",witness)):
        pd.DataFrame(rows).to_csv(dest/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","metrics","choices"):
            paths=[a.root/"e589_evening_bound"/f"s{s}"/f"{name}.csv" for s in range(10,15)]
            pd.concat([pd.read_csv(f, float_precision="round_trip") for f in paths]).to_csv(HERE/f"{name}.csv",index=False)
