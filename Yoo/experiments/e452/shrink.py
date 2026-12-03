"""Shrink conditional action effects toward within-day ensemble means."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e451"))
import effect

model, direct, stable, planner = effect.model, effect.direct, effect.stable, effect.planner
PROJECT="e452_within_day_effects"


@dataclass
class Bank(model.Bank):
    group_effect: np.ndarray


def prepare(case):
    bank=model.build(case)
    individual=bank.remainder-bank.remainder[:,:1]
    group_effect=np.empty_like(individual)
    for day in np.unique(bank.day):
        keep=bank.day==day
        assert keep.sum()==5 and len(np.unique(bank.features[keep,:,6]))==1
        group_effect[keep]=individual[keep].mean(0)
    return Bank(bank.day,bank.features,bank.remainder,bank.air_base,group_effect)


def estimate(bank,keep,query,cost,method):
    low,high=[model.neighbors_for(bank,keep,query,b,10) for b in (0,1)]
    anchor=bank.remainder[low,0].mean(0)+cost[0]
    d=np.empty_like(bank.remainder[0])
    for b,neighbors in enumerate((low,high)):
        selected=model.FIRST==b
        own=(bank.remainder[neighbors][:,selected]-bank.remainder[neighbors][:,:1]).mean(0)
        shared=bank.group_effect[neighbors][:,selected].mean(0)
        fixed=anchor+(cost[b]-cost[0])
        if method=="mix":
            d[selected]=fixed+.5*(own+shared)
            np.testing.assert_allclose(d[selected],.5*((fixed+own)+(fixed+shared)),rtol=0,atol=1e-9)
        else:
            assert method=="mean"
            d[selected]=fixed+shared
    np.testing.assert_array_equal(d[0],anchor)
    return d,bank.air_base[low].mean(0)


def select(banks,eligible,query,cost,method):
    if not all(len(k) for k in eligible):
        return 0,None
    normalized,physical=[],[]
    for bank,keep in zip(banks,eligible):
        d,volume=estimate(bank,keep,query,cost,method)
        physical.append(d)
        scaled=d.copy()
        scaled[...,0]*=100/volume
        normalized.append((scaled-stable.LIMIT)/stable.UNIT)
    _,(i,)=direct.best_index(np.concatenate(normalized,axis=1))
    return int(direct.IDS[i]),physical


def run(root,seed,smoke,*,build=prepare,selector=select,project_name=PROJECT,methods=("mix","mean"),audit_baseline=False,live=model.live,study=None):
    banks=[build(planner.expanded.load(root,seed,w)) for w in stable.WORLDS]
    dyn=model.quality.observer(root)
    if study is None:
        study=planner.prior.pi.HistoricalStudy(seed,root/project_name)
    previous=root/effect.PROJECT/f"s{seed}"
    known=pd.read_csv(previous/"metrics.csv").query("method=='anchored'").set_index(["stage","world","endpoint"])
    metrics,errors=[],[]
    for stage in stable.STAGES:
        for world in stable.WORLDS:
            case=planner.prior.load(root,seed,stage,world)
            cell=stable.load(root,seed,stage,world)
            with np.load(previous/f"{stage}_{world}_anchored.npz") as original:
                np.testing.assert_array_equal(original["day"],case.day)
                np.testing.assert_array_equal(original["member"],case.member)
                original_ids,old_trace=original["mask"],original["trace"]
            if smoke or audit_baseline:
                ids,trace,_,baseline_scores=model.live(study,case,stage,world,dyn,banks,"anchored",selector=effect.select)
                np.testing.assert_array_equal(ids,original_ids)
                np.testing.assert_array_equal(trace,old_trace)
                if audit_baseline:
                    errors.extend(dict(seed=seed,stage=stage,world=world,method="nearest",**v) for v in baseline_scores)
            result={"nearest":(original_ids,old_trace)}
            for method in methods:
                ids,trace,_,scores=live(study,case,stage,world,dyn,banks,method,selector=selector)
                result[method]=ids,trace
                errors.extend(dict(seed=seed,stage=stage,world=world,method=method,**v) for v in scores)
                if not smoke:
                    planner.prior.pi.publish(study.out/f"{stage}_{world}_{method}.npz",day=case.day,member=case.member,
                                             mask=ids,trace=trace)
            for method,(ids,trace) in result.items():
                delta=cell.delta[np.arange(len(ids)),np.searchsorted(stable.MASKS,ids)].mean(0)
                for j,endpoint in enumerate(stable.CONDITIONS):
                    d=delta[j]
                    pct=-100*d[0]/cell.air_base[j]
                    safe=(d[1:]<=stable.LIMIT[1:]+1e-9).all()
                    if method=="nearest":
                        row=known.loc[stage,world,endpoint]
                        np.testing.assert_allclose([*d,pct],row[[*direct.MEASURES,"saving_pct"]].to_numpy(float),rtol=0,atol=1e-8)
                    metrics.append(dict(seed=seed,stage=stage,world=world,method=method,endpoint=endpoint,saving_pct=pct,
                                        safe=safe,half=safe and pct>=.5-1e-9,changed_paths=(trace!=old_trace).any(axis=(1,2)).sum(),
                                        **dict(zip(direct.MEASURES,d))))
            if smoke:
                print(seed,stage,world,"verified nearest reproduction and both alternative controls",flush=True)
                return
        print(seed,stage,"complete",flush=True)
    for name,rows in (("metrics",metrics),("cost_error",errors)):
        pd.DataFrame(rows).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.smoke)
    else:
        for name in ("metrics","cost_error"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            if name=="metrics":
                d.to_csv(HERE/"metrics.csv",index=False)
                d.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            else:
                d.groupby(["seed","stage","world","method","end"])[list(direct.MEASURES)].mean().to_csv(HERE/"cost_mae.csv")
