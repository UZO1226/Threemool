"""Bound mixtures of entire policies generated before each evaluation week."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e670"))
from continuations import build, policy, lottery, solve, ENDS, FIELDS


def load(root):
    b = build(root)
    index = policy.KEY+policy.ID
    ref = pd.read_csv(HERE.parent/"e672/decisions.csv").query("mode=='initial'").set_index(index)
    ref = ref.loc[pd.MultiIndex.from_frame(b.frame[index])]
    cutoffs = ref.cutoff.to_numpy()
    menu = np.zeros((len(ref),24),int)
    with np.load(HERE.parent/"e672/iterations.npz") as archive:
        for date in np.unique(cutoffs):
            rows = np.flatnonzero(cutoffs==date)
            if date+"_rows" in archive:
                idx = archive[date+"_rows"]
                rr = np.searchsorted(idx,rows)
                np.testing.assert_array_equal(idx[rr],rows)
                menu[rows] = np.concatenate([archive[date+"_"+m+"_arms"][:,rr] for m in ("group","pool")]).T
    np.testing.assert_array_equal(menu[:,0],ref.arm)
    np.testing.assert_array_equal(menu[:,12],ref.arm)
    return b,cutoffs,menu


def blocks(b,cuts,menu):
    blocks, paths, conditions = [],{},[]
    weeks = np.unique(cuts)
    for key,rows in b.frame.groupby(policy.KEY).indices.items():
        values = b.delta[rows[:,None],menu[rows]].copy()/len(rows)
        values[...,0] *= 100/b.base[rows,:,0].mean(axis=0)
        values = values.reshape(len(rows),24,8)
        paths[key] = rows,values
        blocks.append(np.stack([values[cuts[rows]==week].sum(axis=0) for week in weeks]))
        conditions.extend((*key,end,field) for end in ENDS for field in FIELDS)
    return pd.DataFrame(conditions,columns=policy.KEY+["end","field"]),np.concatenate(blocks,axis=-1),paths


def row_bound(b,menu,paths,seeds):
    cert,witness = [],[]
    for seed in seeds:
        for period in ("fit","check"):
            rows,a = paths[seed,period,"raw"]
            other,v = paths[seed,period,"refit"]
            np.testing.assert_array_equal(b.frame.iloc[rows][policy.ID],b.frame.iloc[other][policy.ID])
            cost = np.concatenate((a,v),axis=2)
            answer = solve(cost)
            cert.append(dict(seed=seed,stage=period,possible=answer is not None))
            if answer is not None:
                for r in (rows,other):
                    arms = menu[r,answer]
                    d = b.delta[r,arms].mean(axis=0)
                    d[:,0] *= 100/b.base[r,:,0].mean(axis=0)
                    assert (d<=policy.LIMIT+1e-8).all()
                    witness.append(b.frame.iloc[r][policy.KEY+policy.ID].assign(round_id=answer,arm=arms))
    return pd.DataFrame(cert),pd.concat(witness,ignore_index=True) if witness else pd.DataFrame()


def run(root,pilot):
    b,cuts,menu = load(root)
    index,mat,paths = blocks(b,cuts,menu)
    weeks = np.unique(cuts)
    seeds = (11,) if pilot else tuple(range(10,15))
    bounds,choices,checks = [],[],[]
    for size in range(1,len(seeds)+1):
        for subset in combinations(seeds,size):
            for scope in ("fit","check","both"):
                mask = index.seed.isin(subset) & ((scope=="both")|(index.stage==scope))
                use = mat[:,:,mask]
                probs,q,hi,lo = lottery(use)
                tag = dict(scope=scope,seeds="|".join(map(str,subset)),size=size)
                bounds.append(tag|dict(hi=hi,lo=lo,feasible=hi<=1e-8))
                for j,i in zip(*np.where(probs>0)):
                    choices.append(tag|dict(cutoff=weeks[j],round_id=i,weight=probs[j,i]))
                value = (use*probs[:,:,None]).sum(axis=(0,1))
                checks.append(index[mask].assign(**tag,value=value,dual=q))
    table = pd.DataFrame(bounds)
    top = table.query("feasible").groupby("scope")["size"].max().reindex(["fit","check","both"],fill_value=0)
    print("Weekly mixture cap",top.to_dict(),flush=True)
    if top["both"]<4:
        cert,records = row_bound(b,menu,paths,seeds)
        print(cert.pivot(index="seed",columns="stage",values="possible").to_string(),flush=True)
    else:
        cert,records = pd.DataFrame(),pd.DataFrame()
    if not pilot:
        for name,data in (("bounds",table),("weights",pd.DataFrame(choices)),("certificates",pd.concat(checks)),
                          ("path_bounds",cert),("path_witness",records)):
            data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    run(args.root,args.pilot)
