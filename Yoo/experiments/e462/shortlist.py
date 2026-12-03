"""Evaluate restricted sets of guarded flow schedules with a known-outcome selector."""
import argparse
from itertools import combinations
from math import comb
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e461"))
import rank

model, direct, stable, planner = rank.model, rank.direct, rank.stable, rank.planner
PROJECT = "e462_ranked_flow_candidates"
SIZES = (1,3,5,11)
MODES = ("rank","constant","random")


def draw_weights(n, k):
    weights = np.array([comb(n-j-1,k-1)/comb(n,k) for j in range(n)])
    np.testing.assert_allclose(weights.sum(), 1., atol=1e-14)
    if k==3:
        sets = np.array(list(combinations(range(n),k)))
        frequency = np.bincount(sets.min(axis=1),minlength=n)/len(sets)
        np.testing.assert_allclose(weights,frequency,rtol=0,atol=1e-15)
    return weights


def distributions(orders, truth):
    n = len(truth)
    out = np.zeros((len(MODES),len(SIZES),n))
    true_order = np.argsort(truth,kind="stable")
    for j,k in enumerate(SIZES):
        for i,order in enumerate(orders):
            remaining = np.sort(order[:k])
            best = remaining[np.argmin(truth[remaining])]
            out[i,j,best] = 1
        out[-1,j,true_order] = draw_weights(n,k)
    np.testing.assert_allclose(out.sum(axis=-1),1.,rtol=0,atol=1e-14)
    return out


def run(root,seed,smoke):
    banks = [rank.build(planner.expanded.load(root,seed,w)) for w in stable.WORLDS]
    estimator = rank.Ranking()
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    teacher = pd.read_csv(root/"e453_anchor_contrast_information"/dest.name/"choices.csv").query("mode=='own'")
    teacher = teacher.set_index(["stage","world","day","member"]).sort_index()
    metrics, coverage = [], []
    for stage in stable.STAGES:
        for world in stable.WORLDS:
            case = planner.prior.load(root,seed,stage,world)
            cell = stable.load(root,seed,stage,world)
            data = direct.extract(case)
            days = data.days
            excluded = np.unique(np.r_[days-1,days,days+1])
            eligible = {day:[np.flatnonzero((b.day+1<day)&~np.isin(b.day,excluded)) for b in banks] for day in np.unique(days)}
            truth = rank.preference(data.outcomes,data.neutral)
            n, options = truth.shape
            with np.load(root/rank.shrink.effect.PROJECT/dest.name/f"{stage}_{world}_anchored.npz") as old:
                np.testing.assert_array_equal(old["day"],case.day)
                np.testing.assert_array_equal(old["member"],case.member)
                fallback = np.searchsorted(direct.IDS,old["mask"])
            weights = np.zeros((n,len(MODES),len(SIZES),options))
            weights[np.arange(n),:,:,fallback] = 1
            mature = np.zeros(n,dtype=bool)
            for row in np.flatnonzero(data.active):
                keep = eligible[days[row]]
                if any(len(np.unique(b.day[k]))<2 for b,k in zip(banks,keep)):
                    continue
                mature[row] = True
                step = 14+6*((case.code[row]-1)//3)
                feature = np.r_[data.x[row],step,case.actions[0,row,:2]]
                orders = []
                for method in MODES[:2]:
                    center,scale,coef = estimator.fit(banks,keep,method)
                    z = np.r_[1.,(feature-center)/scale][:len(coef)]
                    orders.append(np.argsort(z@coef,kind="stable"))
                weights[row] = distributions(orders,truth[row])
            keys = [(stage,world,str(d),m) for d,m in zip(case.day,case.member)]
            ids = direct.IDS[np.argmax(weights[:,:,-1],axis=-1)]
            best = teacher.loc[keys,"mask"].to_numpy()[mature]
            np.testing.assert_array_equal(ids[mature],np.broadcast_to(best[:,None],ids[mature].shape))
            if smoke:
                for i,method in enumerate(MODES[:2]):
                    with np.load(root/rank.PROJECT/dest.name/f"{stage}_{world}_{method}.npz") as old:
                        np.testing.assert_array_equal(direct.IDS[weights[:,i,0].argmax(axis=-1)],old["mask"])
                print(seed,stage,world,"single and full sets and uniform subset integration verified",flush=True)
                return
            planner.prior.pi.publish(dest/f"{stage}_{world}.npz",day=case.day,member=case.member,
                                     weights=weights,mature=mature,masks=direct.IDS)
            delta = np.einsum("nmsk,nkec->msec",weights,cell.delta)/n
            found = (weights*(truth[:,None,None]==0)).sum(axis=-1)
            for i,method in enumerate(MODES):
                for j,k in enumerate(SIZES):
                    coverage.append(dict(seed=seed,stage=stage,world=world,method=method,k=k,
                                         n=mature.sum(),best=found[mature,i,j].sum()))
                    for h,endpoint in enumerate(stable.CONDITIONS):
                        d = delta[i,j,h]
                        pct = -100*d[0]/cell.air_base[h]
                        safe = (d[1:]<=stable.LIMIT[1:]+1e-9).all()
                        metrics.append(dict(seed=seed,stage=stage,world=world,method=method,k=k,endpoint=endpoint,
                                            safe=safe,half=safe and pct>=.5-1e-9,saving_pct=pct,**dict(zip(direct.MEASURES,d))))
    pd.DataFrame(metrics).to_csv(dest/"metrics.csv",index=False)
    pd.DataFrame(coverage).to_csv(dest/"coverage.csv",index=False)
    print(seed,"complete",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.smoke)
    else:
        for name in ("metrics","coverage"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                d.query("endpoint in ['day','carry']").groupby(["seed","method","k","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
