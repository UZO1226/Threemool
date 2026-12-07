"""Audit sensor timing, direct one-step substitutions and paired statistics."""
from pathlib import Path
import os
import pickle
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1307_OUT',root/'e1307'))
daily = pd.read_csv(out/'daily.csv').set_index(['model','arm','day'])
effects = pd.read_csv(out/'effects.csv').set_index(['model','arm','base','metric'])
alerts = pd.read_csv(out/'alerts.csv').set_index(['model','rule'])
assert (len(daily),len(effects),len(alerts))==(450,30,6)
with np.load(root/'e1287/inputs.npz') as z:
    days,blocks,state,exo,zone = [z[k] for k in ('days','blocks','state','exo','zone')]
rng = np.random.default_rng(0)
draws = np.column_stack([rng.choice(idx,(3000,len(idx))) for idx in
                         (np.flatnonzero(blocks==k) for k in sorted(set(blocks)))])
for model,file in [('legacy','e30/prepared/surrogate.pkl'),('mapped','e35/zone_fix/corrected_surrogate.pkl')]:
    with (root/file).open('rb') as f: fitted = pickle.load(f)
    with np.load(root/f'e1287/{model}.npz') as z: factual=z['factual']
    with np.load(root/f'e1302/{model}.npz') as z: base=z['states'][:2]
    with np.load(out/f'{model}.npz') as z:
        paths,shadow,cmds=z['states'],z['shadow'],z['use_r']
        np.testing.assert_array_equal(z['days'],days)
        assert list(z['arms'])==list('XTM')
    totals=np.zeros((3,7),int)
    for a,label in enumerate('XTMLU'):
        for d,date in enumerate(days):
            path=paths[a,d] if a<3 else base[a-3,d]
            first=np.broadcast_to(state[d,0],(5,1,5))
            cur=np.concatenate((first,path[:,:-1]),axis=1)
            old=np.concatenate((first,cur[:,:-1]),axis=1)
            now=(cur[...,2:]>2).any(-1)
            future=(path[...,2:]>2).any(-1)
            crossed=future & ~now
            reference=zone[d,:95]
            vals=[reference.sum()*.25*(1 if label=='L' else .982),
                  3*(path[...,0]>4).sum(),3*future.sum(),crossed.sum()/5]
            np.testing.assert_allclose(daily.loc[model,label,date],vals,atol=1e-8,rtol=0)
            if a>=3: continue
            gate=cur[...,0]<=4
            trend=(cur[...,2:]+(cur[...,2:]-old[...,2:])>2).any(-1)
            margin=(cur[...,2:]>1.8).any(-1)
            reverse=gate & [now,now|trend,margin][a]
            np.testing.assert_array_equal(reverse,cmds[a,d])
            if label=='X':
                eligible=gate & ~now
                alt=(shadow[d,...,2:]>2).any(-1)
                for i,warn in enumerate([eligible,trend,margin]):
                    mask=eligible & warn
                    totals[i]+=[eligible.sum(),(eligible&future).sum(),mask.sum(),
                                (mask&future).sum(),(mask&~future).sum(),
                                (mask&future&~alt).sum(),(mask&~future&alt).sum()]
            if d!=a+8: continue
            m=a+1
            previous=reference[0]
            for t,raw in enumerate(reference):
                front,back=raw[:2].sum(),raw[2:].sum()
                shift=.018*min(front,back)
                def command(r):
                    amount=shift*(-1 if r else 1)
                    return np.r_[raw[:2]*(.982-amount/(front or 1)),raw[2:]*(.982+amount/(back or 1))]
                def transition(air):
                    feat=np.r_[cur[m,t],exo[d,t],air/1000,previous/1000][None]
                    pred=np.clip(cur[m,t]+[tree.predict(feat)[0] for tree in fitted['models'][m]],0,fitted['hi'])
                    return np.maximum(0,state[d,t+1]+(pred-factual[d,m,t]))
                selected=command(reverse[m,t])
                np.testing.assert_allclose(transition(selected),path[m,t],atol=1e-10,rtol=0)
                if label=='X':
                    np.testing.assert_allclose(transition(command(True)),shadow[d,m,t],atol=1e-10,rtol=0)
                previous=selected
    np.testing.assert_array_equal(totals,alerts.loc[model].loc[['all','T','M']])
    for (arm,base_name,metric),row in effects.loc[model].iterrows():
        v=(daily.loc[(model,arm),metric]-daily.loc[(model,base_name),metric]).loc[days].to_numpy()
        np.testing.assert_allclose(row,[v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5])],rtol=0,atol=1e-10)
print('Verified all warnings, 450 date rows, 30 contrasts, 6 alert rows and 760 individual transitions.')
