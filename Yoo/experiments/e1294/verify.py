"""Rebuild both membership and outcomes from raw samples without using the selection helper."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1294_OUT',root/'e1294'))
with np.load(root/'e1287/inputs.npz') as src:
    dates = src['days']
    index = np.argsort(dates)
    flows = src['zone'].sum(2)
    state = src['state']
win = pd.read_csv(out/'windows.csv').set_index(['pair','slot'])
stages = pd.read_csv(out/'stages.csv').set_index('pair')
pairs = pd.read_csv(out/'pair_means.csv').set_index('pair')
est = pd.read_csv(out/'estimates.csv').set_index('metric')
found = []
for k,(i,j) in enumerate(index[:-1].reshape(-1,2)):
    gap = int((np.datetime64(dates[j])-np.datetime64(dates[i]))/np.timedelta64(1,'D'))
    counts = np.zeros(6,int)
    last = -4
    for t in range(4,92):
        if gap>7: continue
        counts[0] += 1
        prev = flows[[i,j],t-1]
        ratio = flows[[i,j],t]/prev
        left,right = (i,j) if ratio[0]<ratio[1] else (j,i)
        drop,stable = sorted(ratio)
        if not (.90-1e-12<=drop<=.98+1e-12 and .99-1e-12<=stable<=1.01+1e-12): continue
        counts[1]+=1
        prior = [sum(flows[d,t-4:t])/4 for d in (left,right)]
        if max(prior)>1.1*min(prior): continue
        counts[2]+=1
        if abs(state[left,t,0]-state[right,t,0])>.5: continue
        counts[3]+=1
        if abs(max(state[left,t,2:])-max(state[right,t,2:]))>.25: continue
        counts[4]+=1
        if t-last<4: continue
        last=t
        counts[5]+=1
        found.append((k,t))
        row=win.loc[(k,t),:]
        assert (row.cut_day,row.stable_day)==(dates[left],dates[right])
        checks=[]
        for d,before,arm in zip((left,right),prior,('cut_','stable_')):
            after = sum(flows[d,t:t+4])/4
            h = sum(state[d,u,0]>4 for u in range(t+1,t+5))*15
            o = sum(max(state[d,u,2:])>2 for u in range(t+1,t+5))*15
            v = [after,100*(after/before-1),h,o,before,state[d,t,0],max(state[d,t,2:]),
                 state[d,t,0]-state[d,t-4,0],max(state[d,t,2:])-max(state[d,t-4,2:])]
            np.testing.assert_allclose(row[[arm+m for m in est.index]].astype(float),v,atol=1e-10)
            checks.append(np.array(v))
        np.testing.assert_allclose(row[est.index].astype(float),checks[0]-checks[1],atol=1e-10)
    np.testing.assert_array_equal(stages.loc[k].iloc[3:].astype(int),counts)
assert found == list(win.index) and win.index.is_unique
recalc = win.groupby(level='pair')[list(est.index)].mean()
np.testing.assert_array_equal(recalc.index,pairs.index)
np.testing.assert_allclose(recalc,pairs[list(est.index)],atol=1e-10)
rng=np.random.default_rng(0)
if len(pairs)>=2:
    samples = [recalc.iloc[rng.choice(len(pairs),len(pairs))].mean().values for _ in range(3000)]
    np.testing.assert_allclose(est[['mean','lo','hi']].values.T,
                               np.vstack([recalc.mean(),np.percentile(samples,[2.5,97.5],axis=0)]),atol=1e-10)
for m in est.index:
    assert est.loc[m,'discordant_pairs']==win[win[m]!=0].index.get_level_values('pair').nunique()
print('Verified stage counts for',len(stages),'pairs,',len(found),'selected windows, volumes, both threshold outcomes, prior trends and all paired intervals.')
