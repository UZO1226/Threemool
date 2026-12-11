"""Nested blocked calibration of an observation-based daily controller switch."""
import itertools
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from daily_inputs import HERE, OUT

GROUPS = np.repeat(np.arange(1,6), [27,27,27,27,34])
MODELS = ('constant','raw','frozen','full')
COLS = ['save_pct','nh','nh_min','do_min']
QUANTILES = [0,.25,.5,.75,1]


def predict(features, target, train, test):
    assert not np.intersect1d(train,test).size
    if features is None:
        return np.zeros(len(test))
    answers=[]
    for x in features:
        scaler=StandardScaler().fit(x[train])
        head=Ridge(alpha=10,solver='cholesky').fit(scaler.transform(x[train]),target[train])
        answers.append(head.predict(scaler.transform(x[test])))
    return np.mean(answers,axis=0)


def commands(pred, low, high):
    return np.where(pred<=low,0,np.where(pred<=high,1,2))


def calibrate(pred, outcomes):
    thresholds=[-np.inf,*np.quantile(pred,QUANTILES[1:-1]),np.inf]
    candidates=[]
    for lo,hi in itertools.combinations_with_replacement(range(5),2):
        actions=commands(pred,thresholds[lo],thresholds[hi])
        v=outcomes[np.arange(len(actions)),actions].mean(0)
        if v[1]<=.05:
            candidates.append((-v[0],v[1],lo,hi))
    _,_,a,b=min(candidates)
    return thresholds[a],thresholds[b],a,b


def run():
    with np.load(OUT/'daily.npz') as z:
        dates=z['days']
        values=z['outcomes']
        refit=z['refit']
        xs={'constant':None,'raw':z['raw'][None], 'frozen':z['frozen'],'full':z['full']}
    target=values[:,0,1]-values[:,1,1]
    daily, summaries, cal=[],[],[]
    for method,blocks in [('leave',range(1,6)),('past81',(4,5))]:
        for g in blocks:
            train=np.flatnonzero(GROUPS!=g if method=='leave' else GROUPS<=3)
            test=np.flatnonzero(GROUPS==g)
            assert not set(dates[train]) & set(dates[test])
            for model in MODELS:
                x=xs[model]
                oof=np.full(len(train),np.nan)
                for h in np.unique(GROUPS[train]):
                    keep=GROUPS[train]!=h
                    oof[~keep]=predict(x,target,train[keep],train[~keep])
                assert np.isfinite(oof).all()
                lo,hi,li,hii=calibrate(oof,values[train])
                p=predict(x,target,train,test)
                acts=commands(p,lo,hi)
                for date,score in zip(dates[train],oof):
                    cal.append((method,g,model,date,score,lo,hi,li,hii))
                for world,world_values in [('raw',values[test])]+([('refit',refit)] if g==5 else []):
                    used=world_values[np.arange(len(test)),acts]
                    diff=used-world_values[:,1]
                    means=used.mean(0)
                    change=diff.mean(0)
                    safe=bool(means[1]<=.05)
                    extra=bool(change[0]>=.25)
                    summaries.append(dict(method=method,block=g,model=model,world=world,
                                          nh_ok=safe,extra=extra,joint=bool(safe and extra and (change[1:]<=0).all()),
                                          **dict(zip(COLS,means)),**dict(zip(['diff_'+c for c in COLS],change)),
                                          broad=int(sum(acts==0)),base=int(sum(acts==1)),neutral=int(sum(acts==2))))
                    for i,day in enumerate(dates[test]):
                        daily.append((method,g,model,world,day,p[i],acts[i],world_values[i,0,1]-world_values[i,1,1],*used[i]))
    pd.DataFrame(cal,columns=['method','block','model','day','oof','lo','hi','lo_id','hi_id']).to_csv(OUT/'calibration.csv',index=False)
    pd.DataFrame(daily,columns=['method','block','model','world','day','score','action','target',*COLS]).to_csv(OUT/'daily_choices.csv',index=False)
    tab=pd.DataFrame(summaries)
    tab.to_csv(HERE/'folds.csv',index=False)
    result={}
    for name in MODELS:
        main=tab.query("method=='leave' and world=='raw' and model==@name")
        new=tab.query("method=='past81' and world=='raw' and model==@name")
        result[name]=dict(nh_ok=int(main.nh_ok.sum()),extra=int(main.extra.sum()),
                          joint=int(main.joint.sum()),passed=bool(main.nh_ok.all() and main.extra.sum()>=3),
                          later_ok=int(new.nh_ok.sum()),later_mean_extra=float(new.diff_save_pct.mean()),
                          misses_hard=bool(not main[main.block.isin([2,5])].nh_ok.all()))
    strong=(result['full']['passed'] and not any(result[k]['passed'] for k in ('constant','raw','frozen'))
            and result['full']['later_ok']==2 and result['full']['later_mean_extra']>0)
    verdict=dict(models=result,learned_repr_candidate=bool(strong))
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(json.dumps(verdict))


if __name__=='__main__':
    run()
