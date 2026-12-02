"""Choose today's guarded flow sequence using one-day historical recourse scenarios."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e451"))
import effect

model,planner,stable,direct=effect.model,effect.planner,effect.stable,effect.direct
PROJECT="e454_historical_flow_recourse"


def current_scores(d, volume):
    cost=d.copy()
    cost[...,0]*=100/volume[None]
    norm=(cost-stable.LIMIT)/stable.UNIT
    return direct.best_index(norm.reshape(len(d),-1,4))[1][0]


def assemble(items):
    return np.stack([a for a,_ in items],axis=1),np.stack([v for _,v in items])


def load_training(root,seed):
    banks,days=[],[]
    for w in stable.WORLDS:
        case=planner.expanded.load(root,seed,w)
        banks.append(model.build(case))
        sample=direct.extract(case)
        averages={}
        for day in np.unique(sample.days[sample.active]):
            rows=sample.days==day
            assert rows.sum()==5 and sample.active[rows].all()
            d=(sample.outcomes[rows]-sample.neutral[rows,None]).mean(0)
            averages[day]=(d,sample.neutral[rows,:,0].mean(0))
        days.append(averages)
    assert days[0].keys()==days[1].keys()
    archive={k:assemble([v[k] for v in days]) for k in days[0]}
    return banks,archive


class Planner:
    def __init__(self,archive):
        self.archive=archive
        self.cache={}

    def scenarios(self,days):
        key=tuple(days)
        if key not in self.cache:
            records=[self.archive[day] for day in days]
            self.cache[key]=(np.stack([d for d,v in records]),np.stack([v for d,v in records]),
                             np.array([current_scores(d,v) for d,v in records]))
        return self.cache[key]

    def decide(self, forecasts, days, mode, audit=False):
        d,vol=assemble(forecasts)
        if mode=="single":
            return int(direct.IDS[current_scores(d,vol)])
        history,baseline,fixed=self.scenarios(days)
        total=(d[None,:,None]+history[:,None])/2
        total[...,0] *= 200/(vol[None]+baseline)[:,None,None]
        norm=(total-stable.LIMIT)/stable.UNIT
        n,h,k=norm.shape[:3]
        violation,air=direct.scores(norm.reshape(n,h,k,-1,4))
        row=np.arange(n)[:,None]
        column=np.arange(h)[None,:]
        locked=violation[row,column,fixed[:,None]]
        locked_air=air[row,column,fixed[:,None]]
        if mode=="fixed":
            losses,secondaries=locked,locked_air
        else:
            assert mode=="recourse"
            losses=violation.min(2)
            secondaries=np.where(violation==losses[:,:,None],air,np.inf).min(2)
            assert ((losses<locked)|((losses==locked)&(secondaries<=locked_air))).all()
        score=losses.mean(0).round(10)
        tie=secondaries.mean(0).round(10)
        picked=np.lexsort((np.arange(h),tie,score))[0]
        if audit:
            # Recompute two complete candidate comparisons from basic physical units.
            for j in range(n):
                for a in (0,picked):
                    alternatives=[]
                    for b in (range(k) if mode=="recourse" else [fixed[j]]):
                        joint=d[a]+history[j,b]
                        scaled=joint/2
                        scaled[...,0]=100*joint[...,0]/(vol+baseline[j])
                        alternatives.append(direct.scores(((scaled-stable.LIMIT)/stable.UNIT).reshape(-1,4)))
                    np.testing.assert_allclose(min(alternatives),[losses[j,a],secondaries[j,a]],atol=2e-10,rtol=0)
        return int(direct.IDS[picked])

    def live_select(self,banks,eligible,query,cost,mode):
        if not all(len(k) for k in eligible):
            return 0,None
        days=np.unique(banks[0].day[eligible[0]])[-5:]
        np.testing.assert_array_equal(days,np.unique(banks[1].day[eligible[1]])[-5:])
        estimates=[effect.estimate(b,k,query,cost,"anchored") for b,k in zip(banks,eligible)]
        return self.decide(estimates,days,mode),[d for d,v in estimates]


def run(root,seed,smoke):
    banks,history=load_training(root,seed)
    selector=Planner(history)
    study=planner.prior.pi.HistoricalStudy(seed,root/PROJECT)
    dyn=model.quality.observer(root)
    folder=f"s{seed}"
    earlier=pd.read_csv(root/"e453_anchor_contrast_information"/folder/"choices.csv").query("mode=='both'").set_index(
        ["stage","world","day","member"])
    records,scenarios=[],[]
    for stage in stable.STAGES:
        cases={w:planner.prior.load(root,seed,stage,w) for w in stable.WORLDS}
        data=[direct.extract(c) for c in cases.values()]
        dates=data[0].days
        np.testing.assert_array_equal(dates,data[1].days)
        excluded=np.unique(np.r_[dates-1,dates,dates+1])
        options={day:np.array(sorted(d for d in history if d+1<day and d not in excluded))[-5:] for day in np.unique(dates)}
        for day,selected in options.items():
            scenarios.append(dict(seed=seed,stage=stage,day=str(day),sources=",".join(map(str,selected))))
        ideal={m:np.zeros(len(dates),int) for m in ("single","fixed","recourse")}
        audited=False
        for r in np.flatnonzero(data[0].active):
            days=options[dates[r]]
            if not len(days):
                continue
            forecasts=[(s.outcomes[r]-s.neutral[r,None],s.neutral[r,:,0]) for s in data]
            for m in ideal:
                ideal[m][r]=selector.decide(forecasts,days,m,audit=not audited)
            audited=True
        assert audited
        for world,case in cases.items():
            cell=stable.load(root,seed,stage,world)
            expected=earlier.loc[[(stage,world,d,m) for d,m in zip(case.day,case.member)],"mask"].to_numpy()
            np.testing.assert_array_equal(ideal["single"],expected)
            with np.load(root/effect.PROJECT/folder/f"{stage}_{world}_anchored.npz") as original:
                saved_ids,saved_trace=original["mask"],original["trace"]
            result={"estimated_single":(saved_ids,saved_trace)}
            for m,ids in ideal.items():
                result["oracle_"+m]=(ids,case.paths[ids,np.arange(len(ids))])
            for m in (("single","fixed","recourse") if smoke else ("fixed","recourse")):
                ids,trace,_,_=model.live(study,case,stage,world,dyn,banks,m,selector=selector.live_select)
                if m=="single":
                    np.testing.assert_array_equal(ids,saved_ids)
                    np.testing.assert_array_equal(trace,saved_trace)
                result["estimated_"+m]=(ids,trace)
            for method,(ids,trace) in result.items():
                ref=result[method.split("_")[0]+"_single"][1]
                delta=cell.delta[np.arange(len(ids)),np.searchsorted(stable.MASKS,ids)].mean(0)
                for j,end in enumerate(stable.CONDITIONS):
                    d=delta[j]
                    pct=-100*d[0]/cell.air_base[j]
                    safe=(d[1:]<=stable.LIMIT[1:]+1e-9).all()
                    records.append(dict(seed=seed,stage=stage,world=world,method=method,endpoint=end,saving_pct=pct,safe=safe,
                                        half=safe and pct>=.5-1e-9,changed_paths=(trace!=ref).any(axis=(1,2)).sum(),
                                        **dict(zip(direct.MEASURES,d))))
                if not smoke:
                    planner.prior.pi.publish(study.out/f"{stage}_{world}_{method}.npz",day=case.day,member=case.member,mask=ids,trace=trace)
            if smoke:
                print(seed,stage,world,"verified physical two-day lookahead and both single-day controls",flush=True)
                return
        print(seed,stage,"complete",flush=True)
    for name,rows in (("metrics",records),("scenarios",scenarios)):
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
        for name in ("metrics","scenarios"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                d.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
