"""Bound feasible supply changes under the learned 60 and 75 minute continuations."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e683"))
from retrain import Controller, KEY, native, prior
from continuations import lottery, solve, MENUS


def menus(features,programs,context,log):
    out = {name:np.empty((len(log),3*2**sum(free)),int) for name,free in MENUS.items()}
    arms = log.arm.to_numpy()
    for (cut,ctx),r in log.groupby(["cutoff","training_context"]).indices.items():
        label = "native" if ctx==-1 else str(ctx)
        policy = programs[f"{label}_{cut}"]
        if ctx!=-1:
            np.testing.assert_array_equal(context[r],np.full(len(r),ctx))
        for name,(free60,free75) in MENUS.items():
            cases = product(range(3),range(2) if free60 else [None],range(2) if free75 else [None])
            for k,(rank,second,last) in enumerate(cases):
                bit = policy.choose(1+rank,features[r,2*rank,:10]) if second is None else np.full(len(r),second)
                branch = 2*rank+bit
                arm = 2*branch
                if last is None:
                    for b in np.unique(branch):
                        rows = branch==b
                        arm[rows] += policy.choose(4+b,features[r[rows],b,:])
                else:
                    arm += last
                out[name][r,k] = arm
        np.testing.assert_array_equal(out["first"][r,arms[r]//4],arms[r])
        np.testing.assert_array_equal(out["all"][r],np.tile(np.arange(12),(len(r),1)))
    return out


def run(root,pilot):
    bank,_,_ = prior.nearby.load(root)
    x,context = native(root,bank)
    decisions = pd.read_csv(HERE.parent/"e683/decisions.csv")
    ix = pd.MultiIndex.from_frame(bank.frame[KEY])
    old = pd.read_csv(HERE.parent/"e670/bounds.csv").query("menu=='all'").set_index(["seed","stage","scope"])
    records,witnesses = [],[]
    groups = bank.frame.groupby(prior.nearby.policy.KEY).indices
    with np.load(root/"e683_retrained_controllers/controllers.npz") as f:
        programs = {k[:-7]:Controller.restore(f,k[:-7]) for k in f if k.endswith("_center")}
    for method in ("native","requested"):
        log = decisions.loc[decisions["mode"].eq(method)].set_index(KEY).loc[ix].reset_index()
        options = menus(x,programs,context,log)
        for seed,stage in product(([11] if pilot else range(10,15)),("fit","check")):
            for name,menu in options.items():
                blocks = {}
                for world in ("raw","refit"):
                    r = groups[seed,stage,world]
                    delta = bank.delta[r[:,None],menu[r]].copy()/len(r)
                    delta[...,0] *= 100/bank.base[r,:,0].mean(axis=0)
                    blocks[world] = delta.reshape(len(r),menu.shape[1],8)
                np.testing.assert_array_equal(bank.frame.iloc[groups[seed,stage,"raw"]][prior.nearby.policy.ID],
                                              bank.frame.iloc[groups[seed,stage,"refit"]][prior.nearby.policy.ID])
                for scope in ("raw","refit","paired"):
                    worlds = ("raw","refit") if scope=="paired" else (scope,)
                    costs = np.concatenate([blocks[w] for w in worlds],axis=2)
                    picks = solve(costs)
                    _,_,hi,lo = lottery(costs)
                    tag = dict(method=method,seed=seed,stage=stage,menu=name,scope=scope)
                    integer,fractional = picks is not None,hi<=1e-8
                    assert not integer or fractional
                    if name=="all":
                        ref = old.loc[seed,stage,scope]
                        assert (integer,fractional)==(ref.integer,ref.fractional)
                    records.append(tag|dict(integer=integer,fractional=fractional,upper=hi,lower=lo))
                    if integer:
                        for w in worlds:
                            r = groups[seed,stage,w]
                            arm = menu[r,picks]
                            outcome = bank.delta[r,arm].mean(axis=0)
                            outcome[:,0] *= 100/bank.base[r,:,0].mean(axis=0)
                            assert (outcome<=prior.nearby.policy.LIMIT+1e-8).all()
                            witnesses.append(bank.frame.iloc[r][["world","day","member"]].assign(**tag,arm=arm,pick=picks))
    table = pd.DataFrame(records)
    summaries = []
    for form in ("integer","fractional"):
        cells = table.pivot(index=["method","seed","stage","menu"],columns="scope",values=form)
        cells["independent"] = cells.raw & cells.refit
        assert (cells.paired<=cells.independent).all()
        by = cells[["paired","independent"]].stack().unstack("stage")
        by["both"] = by.fit & by.check
        summaries.append(by.reset_index().assign(form=form))
    summary = pd.concat(summaries,ignore_index=True)
    print(summary.query("scope=='paired' and form=='integer'").groupby(["method","menu"])[["fit","check","both"]].sum().to_string(),flush=True)
    if not pilot:
        table.to_csv(HERE/"bounds.csv",index=False)
        pd.concat(witnesses,ignore_index=True).to_csv(HERE/"witness.csv",index=False)
        summary.to_csv(HERE/"by_seed.csv",index=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(args.root,args.pilot)
