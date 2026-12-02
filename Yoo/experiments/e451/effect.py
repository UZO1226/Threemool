"""Plan with common low-flow costs and paired within-trajectory differences."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e449"))
import forecast as model

direct, stable, planner = model.direct, model.stable, model.planner
PROJECT = "e451_common_flow_reference"


def estimate(bank, keep, query, immediate, method):
    low, high = [model.neighbors_for(bank,keep,query,bit,10) for bit in (0,1)]
    low_remainder = bank.remainder[low].mean(0)
    high_remainder = bank.remainder[high].mean(0)
    d = low_remainder + immediate[0]
    upper = model.FIRST==1
    high_cost = high_remainder[upper] + immediate[1]
    if method=="anchored":
        # Compare on the same historical episodes before adding the common low-flow cost.
        paired = (bank.remainder[high][:,upper]-bank.remainder[high][:,:1]).mean(0)
        d[upper] = d[0]+paired+(immediate[1]-immediate[0])
        np.testing.assert_allclose(d[upper]-high_cost,(low_remainder[0]-high_remainder[0])[None].repeat(upper.sum(),axis=0),
                                   atol=1e-8,rtol=0)
    else:
        assert method=="volume"
        d[upper] = high_cost
    if set(low)==set(high):
        np.testing.assert_allclose(d[upper],high_cost,rtol=0,atol=1e-8)
    return d,bank.air_base[low].mean(0)


def select(banks, eligible, query, cost, method):
    if not all(len(keep) for keep in eligible):
        return 0,None
    forecasts, normalized = [], []
    for bank,keep in zip(banks,eligible):
        d,volume = estimate(bank,keep,query,cost,method)
        forecasts.append(d)
        scaled = d.copy()
        scaled[...,0] *= 100/volume
        normalized.append((scaled-stable.LIMIT)/stable.UNIT)
    _,(i,) = direct.best_index(np.concatenate(normalized,axis=1))
    return int(direct.IDS[i]),forecasts


def run(root,seed,smoke):
    banks = [model.build(planner.expanded.load(root,seed,w)) for w in stable.WORLDS]
    study = planner.prior.pi.HistoricalStudy(seed,root/PROJECT)
    dyn = model.quality.observer(root)
    baseline = root/model.PROJECT/f"s{seed}"
    saved = pd.read_csv(baseline/"metrics.csv").query("method=='projected'").set_index(["stage","world","endpoint"])
    metrics,errors = [],[]
    for stage in stable.STAGES:
        for world in stable.WORLDS:
            case = planner.prior.load(root,seed,stage,world)
            cell = stable.load(root,seed,stage,world)
            with np.load(baseline/f"{stage}_{world}_projected.npz") as source:
                np.testing.assert_array_equal(source["day"],case.day)
                np.testing.assert_array_equal(source["member"],case.member)
                original = source["trace"]
                original_ids = source["mask"]
            if smoke:
                ids, trace, _, _ = model.live(study,case,stage,world,dyn,banks,"projected")
                np.testing.assert_array_equal(ids,original_ids)
                np.testing.assert_array_equal(trace,original)
            result = {"original":(original_ids, original)}
            for method in ("volume","anchored"):
                ids,trace,_,cost = model.live(study,case,stage,world,dyn,banks,method,selector=select)
                errors.extend(dict(seed=seed,stage=stage,world=world,method=method,**v) for v in cost)
                result[method] = ids,trace
                if not smoke:
                    planner.prior.pi.publish(study.out/f"{stage}_{world}_{method}.npz",day=case.day,member=case.member,
                                             mask=ids,trace=trace)
            for method,(ids,trace) in result.items():
                delta = cell.delta[np.arange(len(ids)),np.searchsorted(stable.MASKS,ids)].mean(0)
                for j,endpoint in enumerate(stable.CONDITIONS):
                    d = delta[j]
                    pct = -100*d[0]/cell.air_base[j]
                    safe = (d[1:]<=stable.LIMIT[1:]+1e-9).all()
                    if method=="original":
                        row=saved.loc[stage,world,endpoint]
                        np.testing.assert_allclose([*d,pct],row[[*direct.MEASURES,"saving_pct"]].to_numpy(float),atol=1e-8,rtol=0)
                    metrics.append(dict(seed=seed,stage=stage,world=world,method=method,endpoint=endpoint,saving_pct=pct,
                                        safe=safe,half=safe and pct>=.5-1e-9,changed_vs_original=(trace!=original).any(axis=(1,2)).sum(),
                                        changed_vs_volume=(trace!=result["volume"][1]).any(axis=(1,2)).sum(),**dict(zip(direct.MEASURES,d))))
            if smoke:
                print(seed,stage,world,"verified original reproduction, paired cost identities and both live controls",flush=True)
                return
        print(seed,stage,"complete",flush=True)
    pd.DataFrame(metrics).to_csv(study.out/"metrics.csv",index=False)
    pd.DataFrame(errors).to_csv(study.out/"cost_error.csv",index=False)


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
