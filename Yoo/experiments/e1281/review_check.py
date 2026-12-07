"""Independent extraction of review contrasts, matched paths and raw sensor levels."""
import filecmp
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from score import events,samples

root = Path('/home/jio/fcsrl_src/results')
folder = root/'e1281'
target = Path(sys.argv[1])
with np.load(folder/'forecasts.npz') as z:
    paths,x,s,days,blocks = (z[k] for k in ('paths','truth','starts','days','blocks'))
    if len(sys.argv)>2:
        repeat = Path(sys.argv[2])
        with np.load(repeat/'forecasts.npz') as other:
            for key in z.files:
                np.testing.assert_array_equal(z[key],other[key])
        for name in ('scores.csv','daily.csv','effects.csv','gate.json'):
            assert filecmp.cmp(folder/name,repeat/name,shallow=False)
y = x[:,s[:,None]+np.arange(1,13)]
event = events(y)
draw = samples(days,blocks)['stratified']
probs = dict(zip(['P','air','exo','both'],events(paths).mean(3)))
probs['H'] = events(x[:,s,None]).astype(float)
probs['Z'] = np.zeros_like(event,dtype=float)
for world in ('v11','past148'):
    with np.load(root/'e1280'/f'{world}.npz') as old:
        idx = [list(old['days']).index(d) for d in days]
        np.testing.assert_array_equal(old['truth'][idx],x)
        b = old['paths'][3,idx][:,:,s[:,None]+np.arange(12)].transpose(0,2,1,3,4)
        probs[world] = events(b).mean(2)
        print(world,'DO3 15 min bias',np.mean(b[:,:,:,0,4]-y[:,:,None,0,4]))
scores = {a:((p-event)**2).mean((1,2)) for a,p in probs.items()}
rows = []
for a,b in [('P','H'),('P','Z'),('air','Z'),('both','Z'),('both','v11'),('both','past148')]:
    for k,n in enumerate(['NH4','DO']):
        v = (scores[a]-scores[b])[:,k]
        lo,hi = np.quantile(v[draw].mean(1),[.025,.975])
        rows.append(dict(a=a,b=b,endpoint=n,mean=v.mean(),low=lo,high=hi,nonzero=np.count_nonzero(v)))
        if (a,b,k)==('P','H',0):
            print('NH4 nonzero day shares',list(zip(days[v!=0],v[v!=0]/v.sum())),'zero draws',(v[draw].sum(1)==0).mean())
for j in [0,1]:
    print(['P','air'][j],'DO3 15 min bias',np.mean(paths[j,:,:,:,0,4]-y[:,:,None,0,4]))
    for c in (2,3,4):
        pred=(paths[j,...,c]>2).mean(2)>=.5
        print(c-1,'alarms, hits, positives',pred.sum(),(pred&(y[...,c]>2)).sum(),(y[...,c]>2).sum())
print('matched Brier', {a:v.mean(0).tolist() for a,v in scores.items()})
pd.DataFrame(rows).to_csv(target/'review_contrasts.csv',index=False)
manifest=json.loads((root/'e139/main/prefix108/prepared/manifest.json').read_text())
with np.load(root/'e1260/locked.npz') as z:
    allowed=set(z['days'])
src=Path('/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv')
pieces=[]
for chunk in pd.read_csv(src,sep='\t',usecols=['DATETIME','DO_3'],chunksize=96*7):
    day=chunk.DATETIME.str[:10]
    pieces.append(chunk[day.isin(allowed)&(day<=days[-1])].copy())
    if day.iloc[-1]>days[-1]: break
df=pd.concat(pieces)
med=df.groupby(df.DATETIME.str[:10]).DO_3.median()
for name,d in [('fit',sorted(allowed.intersection(manifest['train']))),('eval',days)]:
    print(name,len(d),'DO3 daily median quantiles',med.loc[d].quantile([.05,.5,.95]).to_list())
print('Sep 14,15,30',med.loc[['2021-09-14','2021-09-15','2021-09-30']].to_list())
