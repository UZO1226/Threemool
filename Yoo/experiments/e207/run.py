"""Evaluate factual daily water forecasts and paired early-period control outcomes."""
import argparse
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e193'))
import simulate as park

c=park.choices
METRICS=['air','nh','do']


def record_replay(root):
    split,days=c.folds.load_days(root/'e139/main/prefix148/prepared/data.pkl')
    dates=split['train']+split['val']
    assert len(set(dates))==len(dates)==188 and dates==sorted(dates)
    rows=[]
    for model,folder in [('raw',root/'e139/main/prefix108/prepared'),('refit',root/'e198/prefix108')]:
        dyn=c.trial.fast.FastDynamics(folder/'surrogate.pkl')
        for period,ds in [('fit',dates[:108]),('early',dates[108:148]),('late',dates[148:])]:
            env=c.trial.fast.BatchEnv({d:days[d] for d in ds},dyn)
            eps=c.old.all_episodes(ds,5)
            env.reset(eps)
            sim=[]
            for t in range(95):
                env.step(park.air_to_action(env.x['air'][:,t]))
                sim.append(env.state.copy())
            simulated=np.stack(sim,axis=1)
            observed=env.x['state'][:,1:,:]
            assert observed.shape==simulated.shape==(len(eps),95,5)
            tr=simulated.reshape(len(ds),5,95,5)
            real=observed.reshape(len(ds),5,95,5)[:,0]
            for i,d in enumerate(ds):
                x,y=tr[i],real[i]
                rows.append(dict(model=model,period=period,day=d,
                                 hits=np.count_nonzero(abs(x[:,:,0]-dyn.hi[0])<=1e-8),
                                 nh=(x[:,:,0]>4).sum()*3,do=(x[:,:,2:].max(2)>2).sum()*3,
                                 obs_nh=(y[:,0]>4).sum()*15,obs_do=(y[:,2:].max(1)>2).sum()*15))
    return pd.DataFrame(rows)


def skill(table):
    sample=(np.random.default_rng(0).integers(0,40,size=(10000,8,1))+np.arange(5)).reshape(-1,40)%40
    comparisons=[]
    forecast=[]
    for model,allrows in table.groupby('model'):
        allrows=allrows.set_index('day').sort_index()
        for period in ('early','late'):
            sub=allrows[allrows.period==period]
            prior=(pd.to_datetime(sub.index)-pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            for metric in ('nh','do'):
                key='obs_'+metric
                actual=sub[key].to_numpy()
                sim=sub[metric].to_numpy()
                historical=allrows[allrows.period=='fit'][key].median()
                baselines={'previous_day':allrows.loc[prior,key].to_numpy(),
                           'training_median':np.full(len(actual),historical)}
                for b,base in baselines.items():
                    error=np.abs(sim-actual)
                    ref=np.abs(base-actual)
                    delta=error-ref
                    lo,hi=np.quantile(delta[sample].mean(1),[.025,.975])
                    comparisons.append(dict(model=model,period=period,metric=metric,baseline=b,
                                            observed=actual.mean(),simulated=sim.mean(),mae=error.mean(),
                                            base_mae=ref.mean(),delta=delta.mean(),lower=lo,upper=hi,
                                            bias=(sim-actual).mean(),passed=hi<0,loss=lo>0))
                    forecast.append(pd.DataFrame(dict(day=sub.index,model=model,period=period,metric=metric,
                                                      baseline=b,actual=actual,simulated=sim,base=base)))
    return pd.DataFrame(comparisons),pd.concat(forecast,ignore_index=True)


def compare(root,table):
    early=table[table.period=='early']
    rec=early.groupby('day').hits.sum().sort_index()
    calendar=rec.index.to_numpy()
    archives=[]
    for model in ('raw','refit'):
        folder=root/('e139/main/prefix108/prepared' if model=='raw' else 'e198/prefix108')
        with (folder/'surrogate.pkl').open('rb') as f: cap=pickle.load(f)['hi'][0]
        for seed in range(10,15):
            keys=None
            for arm,exp in [('actor','e199'),('shield_actor','e201')]:
                with np.load(root/exp/model/f'p108_s{seed}/{arm}_1000.npz') as z:
                    ix=list(zip(z['day'],z['member']))
                    assert len(set(ix))==len(ix)==200
                    if keys is not None: assert ix==keys
                    keys=ix
                    v=pd.DataFrame(dict(day=z['day'],hits=(abs(z['nh4']-cap)<=1e-8).sum(1),
                                        air=z['air'].sum(1,dtype=float)*.25,
                                        nh=(z['nh4']>4).sum(1)*15,do=(z['max_do']>2).sum(1)*15))
                g=v.groupby('day').mean()
                assert list(g.index)==list(calendar)
                archives.append(g.reset_index().assign(arm=arm,seed=seed,model=model))
    points=pd.concat(archives,ignore_index=True)
    policy_free=points.groupby('day').hits.sum().loc[calendar].to_numpy()==0
    replay_free=rec.to_numpy()==0
    masks=pd.DataFrame(dict(day=calendar,all_days=True,replay_free=replay_free,policy_free=policy_free,
                            joint_free=replay_free&policy_free))
    results=[]
    for (model,seed),sub in points.groupby(['model','seed']):
        def values(arm):
            return sub[sub.arm==arm].set_index('day').loc[calendar,METRICS].to_numpy()
        d=values('shield_actor')-values('actor')
        for col in masks.columns[1:]:
            keep=masks[col].to_numpy()
            v=d[keep].mean(0) if keep.any() else np.full(3,np.nan)
            win=bool(v[0]<-1e-6 and max(v[1:]) < -1e-8) if keep.any() else None
            results.append(dict(model=model,seed=seed,group=col,days=keep.sum(),
                                **dict(zip(METRICS,v)),win=win))
    return pd.DataFrame(results),masks


def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    t=record_replay(root)
    vals,pred=skill(t)
    effects,masks=compare(root,t)
    for name,frame in [('replay',t),('skill',vals),('forecasts',pred),('effects',effects),('dates',masks)]:
        frame.to_csv(out/f'{name}.csv',index=False)
    print(vals.groupby('period')[['passed','loss']].sum().to_string())
    print(effects.win.eq(True).groupby([effects.group,effects.seed]).all().groupby('group').sum().to_string())
    print(masks.iloc[:,1:].sum().to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    run(a.root,a.out)
