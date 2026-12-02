"""Estimate a neutral run at a matched clock time and preserve its already measured prefix."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e433"))
import planner

prior,contrast,balance=planner.prior,planner.contrast,planner.balance
NAMES=("clock","context","remaining")
PROJECT="e435_clock_neutral"


def totals(path):
    return np.column_stack((.25*path[:,:,0].sum(axis=1),15*(path[:,:,1]>4).sum(axis=1),
                            15*(path[:,:,2]>2).sum(axis=1),path[:,:,1].sum(axis=1)))


def reported(total):
    values=total.copy()
    values[...,3]/=balance.ENDS
    return values


def at_time(trace,start):
    prefix=trace[:,:start]
    partial=totals(prefix)
    now=prefix[:,-1,1:].astype(np.float32).astype(float)
    earlier=prefix[:,-3,1:].astype(np.float32).astype(float)
    x=np.column_stack((now-earlier,.25*prefix[:,-2:,0].sum(axis=1),partial[:,:3],
                       partial[:,3]/start,now))
    return partial,x


def training(root,seed):
    days,traces=[],[]
    for w in prior.pi.WORLDS:
        c=planner.expanded.load(root,seed,w)
        days.extend(c.day)
        traces.append(c.neutral)
    trace=np.concatenate(traces)
    total=np.stack([totals(trace[:,:end]) for end in balance.ENDS],axis=1)
    np.testing.assert_allclose(reported(total),contrast.physical(trace),rtol=0,atol=1e-8)
    return np.array(days,dtype="datetime64[D]"),trace,total


def estimate(case,bank):
    days,trace,total=bank
    eval_days=case.day.astype("datetime64[D]")
    skip=np.unique(eval_days)
    permitted=~np.isin(days,np.r_[skip-1,skip,skip+1])
    results={name:np.zeros((len(eval_days),2,4)) for name in NAMES}
    counts=np.zeros(len(eval_days),int)
    active=np.flatnonzero(case.code)
    starts=12+6*((case.code[active]-1)//3)
    for start in np.unique(starts):
        sample,observations=at_time(trace,start)
        suffix=np.stack([totals(trace[:,start:end]) for end in balance.ENDS],axis=1)
        np.testing.assert_allclose(sample[:,None]+suffix,total,rtol=0,atol=1e-8)
        rows=active[starts==start]
        seen=case.paths[0,rows,:start]
        # The neutral archive is consulted here only to verify common pre-intervention inputs.
        np.testing.assert_array_equal(seen,case.neutral[rows,:start])
        partial,input_x=at_time(seen,start)
        for pos,i in enumerate(rows):
            ix=np.flatnonzero(permitted & (days+1<eval_days[i]))
            if not len(ix):
                for name in NAMES:
                    results[name][i]=reported(partial[pos]*balance.ENDS[:,None]/start)
                continue
            for width in (3,9):
                scale=observations[ix,:width].std(axis=0)
                scale[scale<1e-8]=1.
                distance=np.square((observations[ix,:width]-input_x[pos,:width])/scale).sum(axis=1)
                ranked=ix[np.argsort(distance,kind="stable")]
                _,first=np.unique(days[ranked],return_index=True)
                picked=ranked[np.sort(first)[:5]]
                counts[i]=len(picked)
                assert (days[picked]+1<eval_days[i]).all()
                name="clock" if width==3 else "context"
                results[name][i]=reported(total[picked].mean(axis=0))
                if width==9:
                    value=partial[pos]+suffix[picked].mean(axis=0)
                    results["remaining"][i]=reported(value)
                    np.testing.assert_allclose(value-total[picked].mean(axis=0),
                                               np.broadcast_to(partial[pos]-sample[picked].mean(axis=0),(2,4)),atol=1e-8)
    return results,counts


def run(root,seed,smoke):
    broad=training(root,seed)
    historical=balance.bank(root,seed)
    nodes=planner.make_bank(root,seed)
    study=prior.pi.HistoricalStudy(seed,root/PROJECT)
    hashes=prior.gate.hashes(study.checkpoint)
    references,metrics,choices=[],[],[]
    for stage in ("fit","check"):
        for w in prior.pi.WORLDS:
            case=prior.load(root,seed,stage,w)
            preds,counts=estimate(case,broad)
            truth=contrast.physical(case.neutral)
            previous,_,_=balance.references(case,historical,np.zeros_like(truth))
            actual=contrast.physical(case.paths[planner.IDS]).swapaxes(0,1)
            predictor=planner.Forecaster(nodes,np.unique(case.day.astype("datetime64[D]")))
            rows=np.arange(len(case.day))
            for name,pred in {**preds,"e432":previous}.items():
                for i in np.flatnonzero(case.code):
                    for j,end in enumerate(balance.ENDS):
                        references.append(dict(seed=seed,stage=stage,world=w,method=name,day=case.day[i],
                                               member=case.member[i],end=end,
                                               **dict(zip(balance.NAMES,pred[i,j]-truth[i,j]))))
                if name=="e432":
                    continue
                score=balance.difference(actual,pred[:,None])
                ids=np.array([balance.choose(v) if code else 0 for v,code in zip(score,case.code)])
                mask,debts,n=planner.archived(case,predictor,pred,"independent")
                if smoke and name!="remaining":
                    continue
                deployed=planner.live(study,stage,w,case,predictor,"independent",pred,mask,debts,n)
                for information,m,paths in (("known_actions",planner.IDS[ids],case.paths[planner.IDS[ids],rows]),
                                            ("predicted_actions",mask,deployed)):
                    physical=contrast.physical(paths).mean(axis=0)
                    for j,end in enumerate(balance.ENDS):
                        metrics.append(dict(seed=seed,stage=stage,world=w,method=name,information=information,end=end,
                                            **balance.veto.stats(physical[j],truth.mean(axis=0)[j])))
                    for i in rows:
                        choices.append(dict(seed=seed,stage=stage,world=w,method=name,information=information,
                                            day=case.day[i],member=case.member[i],n=counts[i],mask=m[i]))
                if not smoke:
                    prior.pi.publish(study.out/f"{stage}_{w}_{name}.npz",day=case.day,member=case.member,
                                     code=case.code,mask=mask,trace=deployed)
            if smoke:
                print(seed,"verified prefix conservation, completed-date filters and live decisions",flush=True)
                return
        print(seed,stage,"verified",flush=True)
    assert hashes==prior.gate.hashes(study.checkpoint)
    for name,data in (("references",references),("metrics",metrics),("choices",choices)):
        pd.DataFrame(data).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.seed is not None:
        run(args.root,args.seed,args.smoke)
    else:
        for name in ("metrics","references","choices"):
            table=pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            table.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                table.groupby(["seed","method","information","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            if name=="references":
                ix=["stage","method","end"]
                table[list(balance.NAMES)]=table[list(balance.NAMES)].abs()
                table.groupby(ix)[list(balance.NAMES)].mean().to_csv(HERE/"mae.csv")
