"""Recompute the grouped schedule bounds and the transfer between disjoint dynamics fits."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
e=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(e/'e1143'))
import bound as b
from schedules import ROOT
sys.path.insert(0,str(e/'e1139'))
from assess import stats
out=ROOT/'e1143/review_witnesses'
out.mkdir(parents=True, exist_ok=True)
b.RAW=out
raw=[]; ncurves=[]
for fit in range(113101,113109):
    with np.load(ROOT/f'e1143/fit_{fit}.npz') as z:
        raw.append(z['metrics'].reshape(64,81,5,4).transpose(1,2,0,3))
        days=z['day'];sched=z['schedules']
    with np.load(ROOT/f'e1139/train_{fit}.npz') as z:
        inds=np.flatnonzero((z['arm']=='B')|(z['arm']=='N'))
        t=z['trace'][inds];a,n,d=np.moveaxis(t,-1,0)
        val=np.stack((a.sum(-1)/4,n.mean(-1),15*(n>4).sum(-1),15*(d>2).sum(-1)),-1)
        ncurves.append(val.reshape(6,81,5,4).mean(2).transpose(1,0,2))
X=np.array(raw);N=np.array(ncurves)
def changes(v):
    diff=v-v[:,:1]
    diff[:,:,0]*=-100/v[:,:1,0]
    return diff
def nref(ids,w,air):
    v=np.einsum('bd,dqk->bqk',w,N[ids].mean(0));c=changes(v)
    return np.stack([stats.crossing(row[None,1:],q)[0] if q>=0 else np.full(4,np.nan) for row,q in zip(c,air)])
one=np.ones((1,81))/81;allf=np.arange(8)
E=X-X[:,:,:,:1]; E[...,0]*=-100/X[:,:,:,0,0].mean()
rows=[]
for budget in (1.,1.5):
    ref=nref(allf,one,[budget])[0]
    for name,panel in [('day',E.mean((0,2))),('day_fit',E.mean(2)),('day_member',E.mean(0))]:
        rec=b.solve(panel.reshape(-1,64,4),budget,ref,name); rows.append(rec)
    weights=stats.weights(days);rows2=[]
    for key,ids in enumerate([allf[:4],allf[4:],allf[::2],allf[1::2]]):
        other=np.setdiff1d(allf,ids)
        train=X[ids].mean((0,2));delta=train-train[:,:1];delta[...,0]*=-100/train[:,0,0].mean()
        tag=f'cross{key}'
        b.solve(delta,budget,nref(ids,one,[budget])[0],tag)
        with np.load(out/f'witness_{tag}_{budget}.npz') as z:
            p=np.zeros(81*64);p[z['index']]=z['weight'];p=p.reshape(81,64)
        test=X[other].mean((0,2)); op=np.einsum('ds,dsk->dk',p,test)
        actual=changes(np.stack((weights@test[:,0],weights@op),axis=1))[:,1]
        comp=nref(other,weights,actual[:,0]); gains=comp-actual
        rows2.append(np.column_stack((actual[:,0],gains[:,1:])))
    if budget==1.:crossrows=[]
    for split,vals in list(enumerate(rows2))+[('average',np.mean(rows2,0))]:
        for k,metric in enumerate(['air_pct','gain_nh','gain_minutes','gain_do']):
            crossrows.append([budget,split,metric,*stats.summary(vals[:,k])])
    if budget==1.:
        with np.load(out/'witness_day_1.0.npz') as z:
            p=np.zeros(81*64);p[z['index']]=z['weight']
            print('day frequency',np.mean(p.reshape(81,64)@sched,axis=0))
pd.DataFrame(rows).to_csv(e/'e1143/information.csv',index=False)
df=pd.DataFrame(crossrows,columns=['budget','split','metric','point','lo','hi','valid'])
df.to_csv(e/'e1143/fit_transfer.csv',index=False)
print(df.query("split=='average'").to_string(index=False))
print(pd.DataFrame(rows)[['scope','budget','t','gain_nh','gain_minutes']].to_string(index=False))
