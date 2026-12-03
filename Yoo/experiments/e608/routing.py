"""Find one sensor split per initial plan to select a live controller or proposal."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e597 import compact
from e603 import portfolio

part=portfolio.part
KEYS=portfolio.KEYS


def bank(root,seed,stage):
    frame,cases,old=portfolio.policy_bank(root,seed,stage)
    proposals=part.read(HERE.parent/"e607"/"decisions.csv").query("seed==@seed and stage==@stage")
    aligned=proposals.set_index(KEYS).reindex(pd.MultiIndex.from_frame(frame[KEYS]))
    np.testing.assert_array_equal(aligned.candidate.notna(),frame.program.notna())
    return frame,cases,np.column_stack((old,aligned.candidate.fillna(0).to_numpy(int)))


def apply_rule(frame,rules):
    col,cut,left,right=rules.T
    x=frame[part.FIELDS].to_numpy(float)
    side=(col<0)|(x[np.arange(len(frame)),col.astype(int)]<=cut)
    return np.where(side,left,right).astype(int)


def run(root,seeds,pilot):
    b9=part.read(portfolio.HERE/"bounds.csv").set_index(["seed","scope","horizon"])
    b10=part.read(HERE.parent/"e607"/"bounds.csv").query("anchor=='panel'").groupby(["seed","horizon"]).feasible.all()
    bounds,witness,metrics=[],[],[]
    for seed in seeds:
        tables=[bank(root,seed,s) for s in ("fit","check")]
        frame=pd.concat([t[0] for t in tables],ignore_index=True)
        offers=np.vstack([t[2] for t in tables])
        solutions={}
        for horizon in ("original","long"):
            a,b=[portfolio.support.shared.effects(c,horizon) for _,c,_ in tables]
            cost=np.concatenate([np.concatenate((a,np.zeros_like(a)),axis=2),np.concatenate((np.zeros_like(b),b),axis=2)])
            ranked=cost[np.arange(len(cost))[:,None],offers]
            for width in (9,10):
                possible=b9.loc[(seed,"path",horizon),"feasible"] if width==9 else b10.loc[seed,horizon]
                for scope in ("constant","free"):
                    key=dict(seed=seed,horizon=horizon,width=width,scope=scope)
                    rules=None
                    reason="path_infeasible"
                    if possible:
                        for parent_key in ((horizon,9,scope),(horizon,width,"constant")):
                            if parent_key in solutions and solutions[parent_key] is not None:
                                rules=solutions[parent_key]
                                reason="nested_witness"
                                break
                        if rules is None and horizon=="long" and solutions["original",width,scope] is None:
                            reason="original_infeasible"
                        elif rules is None:
                            values=ranked[:,:width]
                            if scope=="free":
                                rules=compact.solve(frame,values,["parent"],scope,shortlist=True)
                            reason="quartile_witness" if rules is not None else "full_search"
                            if rules is None:
                                rules=compact.solve(frame,values,["parent"],scope)
                    solutions[horizon,width,scope]=rules
                    print(seed,horizon,width,scope,reason,rules is not None,flush=True)
                    bounds.append(dict(**key,feasible=rules is not None,reason=reason))
                    if scope=="constant" and width==9:
                        assert (rules is not None)==b9.loc[(seed,"plan",horizon),"feasible"]
                    if rules is None:
                        continue
                    route=apply_rule(frame,rules)
                    assert (route<width).all()
                    tails=offers[np.arange(len(frame)),route]
                    for f,cases,_ in tables:
                        stage=f.stage.iloc[0]
                        mask=(frame.stage==stage).to_numpy()
                        labels=tails[mask]
                        constant=np.column_stack([-np.ones(len(f)),np.zeros(len(f)),labels,labels])
                        measured,_=part.audit(f,cases,constant,horizon,key|dict(stage=stage))
                        metrics.extend(measured)
                        saved=f[KEYS+["parent"]].assign(**key,stage=stage,route=route[mask],tail=labels)
                        saved[["field","threshold","left","right"]]=rules[mask]
                        witness.append(saved)
        if pilot:
            return
    for name,rows in (("bounds",pd.DataFrame(bounds)),("choices",pd.concat(witness)),("metrics",pd.DataFrame(metrics))):
        rows.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,range(10,15),args.pilot)
