"""Verify alert timing, forecast masking, menu ranking and summaries independently."""
import os
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1310_OUT',root/'e1310'))
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day']).sort_index()
effects=pd.read_csv(out/'effects.csv').set_index(['model','arm','base','metric']).sort_index()
shadow=pd.read_csv(out/'shadow.csv').set_index(['model','rule','day']).sort_index()
assert (len(daily),len(effects),len(shadow))==(540,20,360)
with np.load(root/'e1287/inputs.npz') as z: days,blocks,state,exo,zone=[z[k] for k in ('days','blocks','state','exo','zone')]
with (root/'e35/zone_fix/corrected_surrogate.pkl').open('rb') as f: planner=pickle.load(f)
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(g,(3000,len(g))) for g in (np.flatnonzero(blocks==k) for k in np.unique(blocks))])


def air(raw,h,r,code):
    if code<2: return (h,r)[code]
    rest=np.arange(5)!=code
    s=raw[rest].sum()
    cut=.018*min(raw[code],s)
    result=.982*raw
    result[code]-=cut
    if s>0: result[rest]+=cut*(raw[rest]/s)
    return result


def pred(fit,m,cur,e,flow,old):
    row=np.r_[cur,e,flow/1000,old/1000][None]
    return np.clip(cur+[tree.predict(row)[0] for tree in fit['models'][m]],0,fit['hi'])


for name,file in [('legacy','e30/prepared/surrogate.pkl'),('mapped','e35/zone_fix/corrected_surrogate.pkl')]:
    with (root/file).open('rb') as f: evaluator=pickle.load(f)
    with np.load(out/f'{name}.npz') as z:
        q,choice,scores,stored_alarm=[z[k] for k in ('states','choices','scores','alarms')]
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
    with np.load(root/f'e1307/{name}.npz') as z: x=z['states'][0]; xr=z['use_r'][0]
    with np.load(root/f'e1308/{name}.npz') as z: alternative=z['shadow']; p=z['states'][1]
    with np.load(root/f'e1302/{name}.npz') as z: base=z['states'][:3];h,r=z['flows'][2:4]
    with np.load(root/f'e1287/{name}.npz') as z: factual=z['factual']
    np.testing.assert_array_equal(q[2],p)
    np.testing.assert_array_equal(q[3],x)
    forecasts_checked=0; transitions_checked=0
    for d,date in enumerate(days):
        first=np.broadcast_to(state[d,0],(5,1,5))
        def previous(path):return np.concatenate((first,path[:,:-1]),axis=1)
        for a in range(4):
            cur=previous(q[a,d]);last=previous(cur)
            trend=cur[...,2:]+np.maximum(cur[...,2:]-last[...,2:],0)
            gate=cur[...,0]<=4; alarm=gate&(trend.max(-1)>2)
            np.testing.assert_array_equal(alarm,stored_alarm[a,d])
            active=[gate,alarm,np.zeros_like(gate),gate&(cur[...,2:]<=2).all(-1)][a]
            sc=scores[a,d]
            assert np.isfinite(sc[active]).all() and np.isnan(sc[~active]).all()
            code=np.zeros(active.shape,int)
            if a==2:code=np.where(alarm,trend.argmax(-1)+2,0)
            else:
                valid=sc[...,0]<=sc[...,:1,0]
                code[active]=np.argmin(np.where(valid,sc[...,1],np.inf)[active],axis=-1)
            np.testing.assert_array_equal(code,choice[a,d])
            if a==3:
                baseline=(x[d,...,2:]>2).any(-1)
                changed=(alternative[:,d,...,2:]>2).any(-1)
                available=np.concatenate((baseline[None],changed))
                for label,indices in [('A',code),('G',np.where(alarm,code,0)),('P',np.where(alarm,trend.argmax(-1)+2,0)),('oracle',available.argmin(0))]:
                    after=np.choose(indices,available)
                    vals=[active.sum(),(active&baseline).sum(),(active&baseline&~after).sum(),
                          (active&~baseline&after).sum(),(active&(indices!=0)).sum()]
                    np.testing.assert_array_equal(vals,shadow.loc[name,label,date])
            if d in (0,22,44) and a in (0,1,3):
                # Include an active nondefault decision when one exists.
                loc=np.argwhere(active&(code!=0))
                if not len(loc):loc=np.argwhere(active)
                points=[(d%5,0)]
                if len(loc):points.append(tuple(loc[len(loc)//2]))
                for m,t in set(points):
                    old=zone[d,0]
                    actual_code=xr[d,m].astype(int) if a==3 else code[m]
                    if t:old=air(zone[d,t-1],h[d,t-1],r[d,t-1],actual_code[t-1])
                    flows=[air(zone[d,t],h[d,t],r[d,t],k) for k in range(5)]
                    if active[m,t]:
                        for k,flow in enumerate(flows):
                            targets=np.array([pred(planner,i,cur[m,t],exo[d,t],flow,old) for i in range(5) if i!=m])
                            np.testing.assert_allclose(sc[m,t,k],[targets[:,0].mean(),targets[:,2:].max(1).mean()],atol=1e-10,rtol=0)
                            forecasts_checked+=1
                    rawpred=pred(evaluator,m,cur[m,t],exo[d,t],flows[actual_code[t]],old)
                    nxt=np.maximum(0,state[d,t+1]+(rawpred-factual[d,m,t]))
                    np.testing.assert_allclose(nxt,q[a,d,m,t],atol=1e-10,rtol=0)
                    transitions_checked+=1
        for arm,path in zip('AGPLUH',[*q[:3,d],*base[:,d]]):
            vals=[.25*zone[d,:95].sum()*(1 if arm=='L' else .982),3*(path[...,0]>4).sum(),
                  3*(path[...,2:]>2).any(-1).sum()]
            np.testing.assert_allclose(daily.loc[name,arm,date],vals,atol=1e-8,rtol=0)
    for (a,b,k),row in effects.loc[name].iterrows():
        v=(daily.loc[(name,a),k]-daily.loc[(name,b),k]).loc[days].to_numpy()
        np.testing.assert_allclose(row,[v.mean(),*np.quantile(v[draw].mean(1),[.025,.975])],atol=1e-10,rtol=0)
    print(name,forecasts_checked,'individual candidate scores and',transitions_checked,'transitions checked.')
print('All selections, alert gates, 540 daily rows, 20 intervals and 360 shadow rows verified.')
