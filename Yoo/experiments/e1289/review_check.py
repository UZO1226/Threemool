"""Additional descriptive comparisons requested in the independent review."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
dst = Path(__file__).parent
with np.load(root/'e1287/inputs.npz') as raw:
    zone, obs, days, blocks = [raw[k] for k in ('zone','state','days','blocks')]
extra, exposure, dayrows = [], [], []
for model in ('legacy','mapped'):
    with np.load(root/'e1289'/f'{model}.npz') as z:
        flows, paths = z['flows'], z['states']
    with np.load(root/'e1288'/f'{model}.npz') as z:
        uniform = z['states'][0]
    rank, fixed = paths[1,1], paths[1,0]
    prev = np.concatenate([np.broadcast_to(obs[:,None,:1],rank[:,:,:1].shape),rank[:,:,:-1]],axis=2)
    shift = flows[1,1] - .982*zone[:,None,:95]
    src, dest = shift.argmin(-1)+1, shift.argmax(-1)+1
    diff = (src!=5)|(dest!=4)
    high = prev[...,2:].max(-1)>2
    indices = np.random.default_rng(0)
    boot = np.column_stack([indices.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
    for arm, path in [('rank',rank),('fixed',fixed)]:
        for ref,y in [('uniform',uniform),('logged',obs[:,None,1:]),('fixed',fixed)]:
            if arm == ref: continue
            for channel in ('nh','do'):
                def flags(x):
                    return x[...,0]>4 if channel=='nh' else x[...,2:].max(-1)>2
                delta = ((flags(path).astype(int)-flags(y)).sum(2)*15).mean(1)
                lo,hi = np.quantile(delta[boot].mean(1),[.025,.975])
                extra.append((model,arm,ref,channel,delta.mean(),lo,hi))
                dayrows.extend(zip([model]*len(days),[arm]*len(days),[ref]*len(days),[channel]*len(days),days,delta))
    for arm, flow in zip(('fixed','rank'),flows[1]):
        print(model,arm,'zone 1..5 percent',100*flow.sum((0,1,2))/(5*zone[:,:95].sum((0,1))))
    for a in (3,4,5):
        for b in (3,4,5):
            if a!=b: exposure.append((model,a,b,np.mean((src==a)&(dest==b)),np.mean(((src==a)&(dest==b))[high])))
    print(model,'rank different (all, high), high fraction',diff.mean(),diff[high].mean(),high.mean())
    for i in (0,3):
        change = fixed[:,:,0,i]-uniform[:,:,0,i]
        print(model,'first decrease/increase, column',i,np.mean(change<0),np.mean(change>0))
    for k in (0,1):
        print(model,'identical first fixed and uniform',k,np.all(paths[k,0,:,:,0]==uniform[:,:,0],axis=-1).sum())
        print(model,'mean absolute rank vs fixed NH4',k,np.abs(paths[k,1,...,0]-paths[k,0,...,0]).mean())
pd.DataFrame(extra,columns='model arm ref channel mean lo hi'.split()).to_csv(dst/'review_effects.csv',index=False)
pd.DataFrame(exposure,columns='model source destination share share_prior_high'.split()).to_csv(dst/'review_exposure.csv',index=False)
frame=pd.DataFrame(dayrows,columns='model arm ref channel day minutes'.split())
frame.to_csv(dst/'review_days.csv',index=False)
for key,g in frame.query("arm=='rank' and ref=='fixed'").groupby(['model','channel']):
    print(key,'zeros',sum(g.minutes==0),'sum',sum(g.minutes),'largest positive',list(zip(g.nlargest(3,'minutes').day,g.nlargest(3,'minutes').minutes)))
