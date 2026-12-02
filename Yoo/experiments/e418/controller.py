"""Fit and replay the future-air price controller using dates disjoint from evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import rebound

prior = rebound.prior
PROJECT = "e418_rebound_controller"


def held_predictions(cases, data, keep, weeks, estimator):
    day=cases["raw"].day
    predictions={w:np.full_like(s.step,np.nan) for w,s in data.items()}
    for week in np.unique(weeks[keep]):
        held=keep & (weeks==week)
        allowed=keep & prior.policy.eligible(day,day[held],True)
        assert allowed.any() and not (held&allowed).any()
        model=estimator(allowed)
        for w,s in data.items():
            predictions[w][:,held]=model.predict(s.x[:,held],s.step[:,held])
    assert all(np.isfinite(v[:,keep]).all() for v in predictions.values())
    return predictions


def replay(study,stage,world,c,models,model_ids,prices,pred):
    start=np.where(c.code,6*((c.code-1)//3)+12,120)
    prefix=np.zeros(len(start),int)
    visits=np.zeros((len(start),4),int)
    def switch(t,obs,log,base,goal,candidate,accepted):
        use=(start==t)&(candidate<base)
        rows=np.flatnonzero((start+2<=t)&(t<start+6))
        if len(rows):
            slot=t-start[rows]-2
            width=1<<slot
            node=width-1+prefix[rows]
            feasible=np.where(accepted,candidate,base)
            low,high=np.minimum(base,feasible),np.maximum(base,feasible)
            z=study.agent.encoder.zs(study.agent._t(study.agent.obs_normalizer(obs)))
            lr=prior.gate.risk(study.agent,z,low,False)
            hr=prior.gate.risk(study.agent,z,high,False)
            actions=np.column_stack((low,high,lr,hr,base))[rows]
            np.testing.assert_array_equal(actions,c.actions[node,rows])
            np.testing.assert_array_equal(obs[rows],c.sensors[node,rows])
            x=rebound.features(obs[rows],actions,slot)
            step=(high[rows]-low[rows])/prior.pi.AIR_MAX
            air=np.empty(len(rows))
            for i in np.unique(model_ids[rows]):
                match=model_ids[rows]==i
                air[match]=models[i].predict(x[match],step[match])
            np.testing.assert_array_equal(air,pred[node,rows])
            choose=rebound.choose(actions,air,prices[rows])
            prefix[rows]+=width*choose
            use[rows]=np.where(choose,candidate[rows]>base[rows],candidate[rows]<base[rows])
            visits[rows,slot]+=1
        return use
    trace,_=prior.pi.simulate(study,world,study.dates[stage],c.code,"both",initial_pulse=False,recovery_switch=switch)
    np.testing.assert_array_equal(visits,np.repeat((c.code>0)[:,None],4,axis=1))
    np.testing.assert_array_equal(prefix,rebound.route(c.actions,pred,prices))
    np.testing.assert_array_equal(trace,c.paths[prefix,np.arange(len(prefix))])
    return trace,prefix


def run(root,seed,smoke):
    fit={w:prior.load(root,seed,"fit",w) for w in prior.pi.WORLDS}
    data={w:rebound.samples(c) for w,c in fit.items()}
    day=fit["raw"].day
    weeks=pd.DatetimeIndex(day).to_period("W").astype(str).to_numpy()
    cache={}
    def estimator(mask):
        key=mask.tobytes()
        if key not in cache:
            cache[key]=rebound.fit(data,mask)
        return cache[key]

    # Frozen immediate-cost comparator uses the original positive-cost breakpoints.
    immediate={w:s.step for w,s in data.items()}
    previous=pd.read_csv(root/prior.PROJECT/f"s{seed}"/"rules.csv",float_precision="round_trip").query('scope=="training"').set_index(["stage","fold"])
    records,metrics,errors=[],[],[]
    study=prior.pi.HistoricalStudy(seed,root/PROJECT) if not smoke else None
    hashes=prior.gate.hashes(study.checkpoint) if study else None
    for stage in (("fit",) if smoke else ("fit","check")):
        cases=fit if stage=="fit" else {w:prior.load(root,seed,stage,w) for w in prior.pi.WORLDS}
        test_data=data if stage=="fit" else {w:rebound.samples(c) for w,c in cases.items()}
        evaluation_weeks=pd.DatetimeIndex(cases["raw"].day).to_period("W").astype(str).to_numpy()
        model_ids=np.full(len(evaluation_weeks),-1,int)
        prices=np.full(len(model_ids),np.nan)
        models=[]
        predicted={w:np.full_like(s.step,np.nan) for w,s in test_data.items()}
        folds=np.unique(evaluation_weeks) if stage=="fit" else ["all"]
        for fold in folds:
            use=evaluation_weeks==fold if stage=="fit" else np.ones(len(model_ids),bool)
            keep=prior.policy.eligible(day,cases["raw"].day[use],stage=="fit")
            old=previous.loc[(stage,fold)]
            control,score=rebound.select(fit,immediate,keep,prior.grid(fit,keep))
            assert bool(old.feasible)==np.isfinite(score)
            if np.isfinite(score):
                np.testing.assert_allclose(score,old.minimum,rtol=0,atol=1e-8)
            assert control==old.price or (control==-1 and np.isposinf(old.price))
            for w,c in cases.items():
                np.testing.assert_array_equal(rebound.route(c.actions[:,use],test_data[w].step[:,use],np.full(use.sum(),control)),
                                              prior.route(c.actions[:,use],np.full(use.sum(),old.price)))
            training=held_predictions(fit,data,keep,weeks,estimator)
            options=rebound.grid(fit,training,keep)
            p,score=rebound.select(fit,training,keep,options)
            model=estimator(keep)
            model_ids[use]=len(models)
            models.append(model)
            prices[use]=p
            for w,s in test_data.items():
                predicted[w][:,use]=model.predict(s.x[:,use],s.step[:,use])
            records.append(dict(seed=seed,stage=stage,fold=fold,days=len(set(day[keep])),price=p,
                                candidates=len(options),minimum=score if np.isfinite(score) else None,
                                feasible=np.isfinite(score),intercept=model.intercept,weight=json.dumps(model.weight.tolist()),
                                center=json.dumps(model.center.tolist()),scale=json.dumps(model.scale.tolist())))
            if smoke:
                print(seed,"verified nested held-week estimate and immediate-price control",flush=True)
                return
        assert np.all(model_ids>=0) and not np.isnan(prices).any()
        for w,c in cases.items():
            s=test_data[w]
            pred=predicted[w]
            trace,choice=replay(study,stage,w,c,models,model_ids,prices,pred)
            prior.pi.publish(study.out/f"{stage}_{w}.npz",day=c.day,member=c.member,code=c.code,
                             price=prices,mask=choice,trace=trace)
            for slot in range(4):
                n=(1<<slot)-1
                for i in np.flatnonzero(s.step[n]>0):
                    errors.append(dict(seed=seed,stage=stage,world=w,slot=slot+1,day=c.day[i],member=c.member[i],
                                       actual=s.target[n,i]*rebound.VOLUME,estimate=pred[n,i]*rebound.VOLUME,
                                       immediate=s.step[n,i]*rebound.VOLUME))
            for end in prior.capacity.ENDS:
                ref=prior.capacity.report.physical(c.neutral,end).mean(0)
                diff=prior.capacity.report.physical(trace,end).mean(0)-ref
                saving=-100*diff[0]/ref[0]
                safe=(diff[1:]<=prior.capacity.LIMIT[1:]+1e-9).all()
                metrics.append(dict(seed=seed,stage=stage,world=w,end=end,saving_pct=saving,safe=safe,
                                    half=safe and saving>=.5,**dict(zip(prior.capacity.report.MEASURES,diff))))
    assert hashes==prior.gate.hashes(study.checkpoint)
    for name,rows in (("rules",records),("metrics",metrics),("predictions",errors)):
        pd.DataFrame(rows).to_csv(study.out/(name+".csv"),index=False)
    print(seed,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    rebound.test()
    if args.seed is not None:
        run(args.root,args.seed,args.smoke)
    else:
        for name in ("metrics","rules","predictions"):
            data=pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/(name+".csv")) for s in range(10,15)])
            data.to_csv(rebound.HERE/(name+".csv"),index=False)
            if name=="predictions":
                keys=["seed","stage","world","day","member","slot"]
                actual=pd.read_csv(rebound.HERE.parent/"e414"/"events.csv").query('kind!="unchanged"').set_index(keys).sort_index()
                evaluated=data.set_index(keys).sort_index()
                pd.testing.assert_index_equal(evaluated.index,actual.index)
                np.testing.assert_allclose(evaluated.actual,actual.air_120,rtol=0,atol=1e-8)
                np.testing.assert_allclose(evaluated.immediate,actual.first_air,rtol=0,atol=1e-8)
                summaries=[]
                for (seed,stage,world),block in data.groupby(["seed","stage","world"]):
                    for method in ("estimate","immediate"):
                        guess=block[method]
                        truth=block.actual
                        summaries.append(dict(seed=seed,stage=stage,world=world,method=method,n=len(truth),
                                              mae_m3=float((truth-guess).abs().mean()),
                                              actual_savings=int((truth<0).sum()),predicted_savings=int((guess<0).sum()),
                                              correct_savings=int(((truth<0)&(guess<0)).sum()),
                                              correct_sign=int(((truth<0)==(guess<0)).sum())))
                pd.DataFrame(summaries).to_csv(rebound.HERE/"prediction_summary.csv",index=False)
            if name=="metrics":
                data.groupby(["seed","stage"]).half.all().to_csv(rebound.HERE/"by_seed.csv")
