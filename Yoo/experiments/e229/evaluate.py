"""Replay held-member residual decisions and compare to a terminal-matched planner."""
import sys
import json
import numpy as np
import pandas as pd
import torch
import joblib
from residual import ROOT,OUT,ALLOW,f,metrics,simulate,world,make_agent,roll


def controls(w,env,model,floor,eps):
    ref={}
    with np.load(ROOT/f'e217/early/{w}/record/record.npz') as z:
        ix={e:i for i,e in enumerate(zip(z['day'],z['member']))}
        idx=[ix[e] for e in eps]
        ref['record']=np.stack([z[k][idx] for k in ('air','nh4','max_do')],axis=-1)
    scales={};before={};neutral={}
    for shard in range(2):
        with np.load(ROOT/f'e226/{w}/omit{shard}.npz') as z:
            for i,e in enumerate(zip(z['day'],z['member'])):
                scales[e]=z['scales'][:,i]
                before[e]=z['trace'][i]
        with np.load(ROOT/f'e225/{w}/fixed100_{shard}.npz') as z:
            neutral.update(zip(zip(z['day'],z['member']),z['trace']))
    env.reset(eps)
    multipliers=np.stack([scales[e] for e in eps])
    trace=[]
    for t in range(95):
        factor=multipliers[:,t//12,int(t%12>=6)] if t<84 else 1.
        flow=f.command(model,env.state,env.x['exo'][:,t],factor,floor)
        _,_,_,_,info=env.step(f.park.air_to_action(flow))
        trace.append(np.c_[info['air'],env.state[:,0],env.state[:,2:].max(1)])
    ref['planner']=np.stack(trace,axis=1)
    np.testing.assert_allclose(ref['planner'][:,:84],np.stack([before[e][:84] for e in eps]),rtol=0,atol=1e-8)
    ref['neutral']=np.stack([neutral[e] for e in eps])
    return ref


def evaluate(w):
    train,dates,env,floor=world(w)
    _,_,original,_=world(w,exact=True)
    eps=[(d,m) for d in dates for m in range(5)]
    model=joblib.load(ROOT/'e225/feedback.joblib')
    ref=controls(w,original,model,floor,eps)
    target=metrics(ref['record'])
    rows=[]
    def add(arm,seed,h):
        for (d,m),v,base in zip(eps,metrics(h),target):
            rows.append((w,d,m,arm,seed,100*(1-v[0]/base[0]),*(v[1:]-base[1:])))
    for arm,h in ref.items():add(arm,-1,h)
    folder=OUT/'eval'/w
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'controls.npz',**ref,day=[d for d,m in eps],member=[m for d,m in eps])
    specs=[]; scales=[]; histories=[]; train_rows=[]
    for seed in range(8):
        samples=None
        for arm in ('ppo','frozen','full'):
            path=OUT/arm/f'seed{seed}'
            assert json.loads((path/'complete.json').read_text())['steps']==72960
            paired=np.load(path/'sampled.npy')
            if samples is not None:np.testing.assert_array_equal(paired,samples)
            samples=paired
            agent=make_agent(arm,seed)
            actor=agent.pi[-1].weight.detach().clone()
            if arm!='ppo':
                initial={k:v.clone() for k,v in agent.fixed_encoder.state_dict().items()}
            agent.load(path/'last')
            assert not torch.equal(actor,agent.pi[-1].weight)
            if arm!='ppo':
                assert all(torch.equal(v,initial[k]) for k,v in agent.fixed_encoder.state_dict().items())==(arm=='frozen')
            env.reset(eps)
            _,h,a=roll(agent,env,model,floor,False)
            add(arm,seed,h)
            specs.append(f'{arm}_{seed}');scales.append(a);histories.append(h)
            if w=='raw':
                with np.load(OUT/'neutral.npz') as z:
                    env.reset(list(zip(z['day'],z['member'])))
                    _,tr,_=roll(agent,env,model,floor,False)
                    vs,base=metrics(tr),metrics(z['trace'])
                    delta=vs[:,1:]-base[:,1:]
                    train_rows.append((arm,seed,100*(1-vs[:,0]/base[:,0]).mean(),
                                       (delta<=ALLOW).all(1).mean(),*delta.mean(0)))
            print(w,arm,seed,'evaluation complete',flush=True)
    # All modes and seeds, all five members of three fixed dates, native sklearn.
    take=np.array([n for n,(d,m) in enumerate(eps) if d in (dates[0],dates[16],dates[-1])])
    original.reset([eps[n] for n in take])
    a=np.stack(scales,axis=1)[take]
    mult=np.concatenate([1+.3*a,np.ones((*a.shape[:2],1))],axis=2)
    check=simulate(original,floor,model,mult)[0]
    np.testing.assert_allclose(check,np.stack(histories,axis=1)[take],rtol=0,atol=1e-7)
    np.savez_compressed(folder/'policies.npz',specs=specs,actions=scales,trace=histories,
                        day=[d for d,m in eps],member=[m for d,m in eps])
    pd.DataFrame(rows,columns=['world','day','member','arm','seed','saving','nh','nhmin','domin']).to_csv(folder/'cells.csv',index=False)
    if train_rows:
        pd.DataFrame(train_rows,columns=['arm','seed','saving_feedback','fraction_days_ok','nh','nhmin','domin']).to_csv(OUT/'train_performance.csv',index=False)


def summary():
    data=pd.concat([pd.read_csv(OUT/f'eval/{w}/cells.csv') for w in ('raw','refit')],ignore_index=True)
    keys=['world','arm','seed']
    members=data.groupby(keys+['member'])[['saving','nh','nhmin','domin']].mean()
    members['water']=(members[['nh','nhmin','domin']].to_numpy()<=ALLOW).all(1)
    members.to_csv(OUT/'members.csv')
    s=members.xs(4,level='member').copy()
    s['all_saving']=members.saving.groupby(keys).mean()
    s['all_water']=members.water.groupby(keys).sum()
    s.to_csv(OUT/'summary.csv')
    records=[]
    for seed in range(8):
        for arm in ('ppo','frozen','full'):
            policy=[];extra=[];target=[]
            for w in ('raw','refit'):
                row=s.loc[w,arm,seed]
                planner=s.loc[w,'planner',-1]
                policy.append(row.water and row.saving>=planner.saving+1)
                extra.append(arm=='full' and row.water and all(row.saving>s.loc[w,b,seed].saving for b in ('ppo','frozen')))
                target.append(row.water and row.saving>=5)
            records.append((arm,seed,all(policy),all(extra),all(target)))
    result=pd.DataFrame(records,columns=['arm','seed','beats_planner','representation','team_target'])
    result.to_csv(OUT/'decision.csv',index=False)
    print(result.groupby('arm')[['beats_planner','representation','team_target']].sum())
    print(s.groupby(['world','arm']).mean().round(3))


if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:evaluate(sys.argv[1])
