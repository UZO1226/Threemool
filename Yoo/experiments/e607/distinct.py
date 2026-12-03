"""Rank one extra continuation by observed separation in historical supplied volume."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e605 import neighbors as prior
from e605.verify import integers

part=prior.part


def separation(cost,offered):
    air=cost[...,0]
    # Rows, candidate actions, offered actions, endpoints.
    difference=np.abs(air[:,:,None,:]-air[:,None,offered,:])
    return (difference>1e-7).any(axis=3).all(axis=2).mean(axis=0)


def run(root,pilot):
    predict=prior.memory(root)
    old=part.read(prior.HERE/"decisions.csv").set_index(["seed","stage",*prior.portfolio.KEYS])
    previous=part.read(HERE.parent/"e606"/"decisions.csv").set_index(old.index.names)
    outcomes,choices,bounds,physical,witnesses=[],[],[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            frame,cases,panel=prior.portfolio.policy_bank(root,seed,stage)
            rr=np.arange(len(frame))
            ref=panel[:,prior.REF]
            proposal=ref.copy()
            probs={m:np.eye(9)[ref] for m in ("distinct","random_gate","random_matched")}
            records=[]
            for r,row in frame.dropna(subset=["program"]).iterrows():
                key=(seed,stage,row.world,row.day,row.member)
                earlier=old.loc[key]
                aligned=previous.loc[key]
                p=int(row.program)
                offered=np.unique(np.where(panel[r]==0,1+p%8,panel[r]))
                menu=[a for a in range(1,9) if a not in offered]
                assert menu==integers(earlier.menu)
                cutoff=part.late.gate.monday(np.datetime64(frame.day.min() if stage=="check" else row.day,"D"))
                scores,dates,rates=predict(cutoff,int(row.parent),row[part.FIELDS].to_numpy(float),
                                           neighborhood_stat=lambda c:separation(c,offered))
                ready=scores is not None and bool(menu)
                assert ready==earlier.eligible
                chosen=ref[r]
                rate=prior_rate=np.nan
                if ready:
                    assert dates==[earlier.donors_raw,earlier.donors_refit]
                    novelty=np.min(rates,axis=0)
                    assert (novelty[offered]==0).all()
                    baseline=ref[r] or 1+p%8
                    old_best=min(menu,key=lambda a:scores[a])
                    assert old_best==earlier.candidate
                    assert (old_best if scores[old_best]<scores[baseline] else ref[r])==aligned.chosen
                    best=min(menu,key=lambda a:(-novelty[a],scores[a],a))
                    proposal[r]=best
                    chosen=best if scores[best]<scores[baseline] else ref[r]
                    rate,prior_rate=novelty[best],novelty[old_best]
                    for m,ls in (("random_gate",[a if scores[a]<scores[baseline] else ref[r] for a in menu]),
                                 ("random_matched",menu if chosen==best else [ref[r]])):
                        probs[m][r]=np.bincount(ls,minlength=9)/len(ls)
                probs["distinct"][r]=np.eye(9)[chosen]
                records.append(dict(seed=seed,stage=stage,world=row.world,day=row.day,member=row.member,
                                    eligible=ready,previous=int(earlier.candidate),candidate=proposal[r],chosen=chosen,
                                    prior_chosen=int(aligned.chosen),natural=ref[r],rate=rate,prior_rate=prior_rate))
            active=rr[frame.program.notna()]
            for world,(day,member,routes,paths,off) in zip(("raw","refit"),cases):
                mask=(frame.world==world).to_numpy()
                local_rr=np.flatnonzero(mask)
                trace=paths[routes.T,np.arange(len(day))[:,None],:,0]
                for i in np.flatnonzero(frame.loc[mask,"program"].notna().to_numpy()):
                    r=local_rr[i]
                    rec=records[int(np.searchsorted(active,r))]
                    flow=trace[i]
                    rec["novel_flow"]=(flow[panel[r]]!=flow[rec["candidate"]]).any(axis=1).all()
                    rec["changed_flow"]=(flow[ref[r]]!=flow[rec["chosen"]]).any()
                outcomes.extend(prior.evaluate((day,member,routes,paths,off),
                                {m:q[mask] for m,q in probs.items()},dict(seed=seed,stage=stage,world=world)))
            choices.extend(records)
            for horizon in ("original","long"):
                cost=prior.portfolio.support.shared.effects(cases,horizon)
                for anchor,base in (("natural",ref[:,None]),("panel",panel)):
                    allowed=np.zeros((len(rr),9),bool)
                    allowed[rr[:,None],base]=True
                    allowed[rr,proposal]=True
                    ids=prior.feasible(cost,allowed)
                    key=dict(seed=seed,stage=stage,anchor=anchor,horizon=horizon)
                    bounds.append(dict(**key,feasible=ids is not None))
                    if ids is not None:
                        rules=np.column_stack([-np.ones(len(rr)),np.zeros(len(rr)),ids,ids])
                        measured,_=part.audit(frame,cases,rules,horizon,key)
                        physical.extend(measured)
                        witnesses.append(frame[prior.portfolio.KEYS].assign(**key,tail=ids))
            if pilot:
                return
    df=pd.DataFrame(outcomes)
    prev=part.read(HERE.parent/"e606"/"metrics.csv").query("method=='random_gate'")
    idx=["seed","stage","world","end"]
    cols=["air","nh","do","mean_nh","saving"]
    actual=df.query("method=='random_gate'").set_index(idx)
    np.testing.assert_allclose(actual[cols],prev.set_index(idx).loc[actual.index,cols],rtol=0,atol=1e-8)
    for name,data in (("metrics",df),("decisions",pd.DataFrame(choices)),("bounds",pd.DataFrame(bounds)),
                      ("witness_metrics",pd.DataFrame(physical)),("witness_choices",pd.concat(witnesses))):
        data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.pilot)
