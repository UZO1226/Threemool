"""Rebuild the comparison from independent e1218 daily outcomes and e1210 reference paths."""
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
past = pd.read_csv(here.parent/'e1218/daily.csv')
days = sorted(set(past.day))
assert len(days)==33
metrics = ['air','nh4','do']
refs = []
for world,group in product(['v11','past148'],['even','odd']):
    by_seed = []
    for seed in range(int(group=='odd'),8,2):
        with np.load(f'/home/jio/fcsrl_src/results/e1210/{world}_{seed}.npz') as z:
            np.testing.assert_array_equal(z['days'],days)
            raw, names = z['values'], z['arms'].tolist()
        by_day = []
        for i in range(33):
            block = raw[:,5*i:5*(i+1)]
            rows = []
            for arm in ['record','full_zero']:
                p = block[names.index(arm)]
                rows.append([p[:,:,0].sum()/20,3*np.count_nonzero(p[:,:,1]>4),3*np.count_nonzero(p[:,:,2]>2)])
            by_day.append(rows)
        by_seed.append(by_day)
    for day, rows in zip(days,np.mean(by_seed,0),strict=True):
        refs.extend([[world,group,arm,day,*row] for arm,row in zip(['record','prior'],rows,strict=True)])
ref = pd.DataFrame(refs,columns=past.columns)
past['arm'] = past.arm.replace({'full':'full_ensemble','frozen':'frozen_ensemble'})
expected = pd.concat([past,ref]).rename(columns={'arm':'method'})
keys = ['world','group','method','day']
daily = pd.read_csv(here/'daily.csv')
assert len(daily)==792 and not daily.duplicated(keys).any()
pd.testing.assert_frame_equal(daily.set_index(keys)[metrics].sort_index(),expected.set_index(keys)[metrics].sort_index(),rtol=1e-11)
expected['period'] = np.where(expected.day<=days[15],'early','late')
by = ['world','period','group','method']
levels = expected.groupby(by)[metrics].mean()
pd.testing.assert_frame_equal(levels,pd.read_csv(here/'levels.csv').set_index(by),rtol=1e-11)
pair = pd.read_csv(here/'pairs.csv').set_index(by+['reference'])
joint = pd.read_csv(here/'joint.csv').set_index(['method','reference'])
routes = pd.read_csv(here/'transfer.csv').set_index(['source','target'])
assert len(pair)==240 and len(joint)==30 and len(routes)==4 and all(z.index.is_unique for z in [pair,joint,routes])
wins = {}
for w,t in product(['v11','past148'],['early','late']):
    wins[w,t] = set()
    for a,b in permutations(sorted(set(expected.method)),2):
        ok = []
        for g in ['even','odd']:
            x,y=levels.loc[w,t,g,a],levels.loc[w,t,g,b]
            delta=x-y
            row=pair.loc[w,t,g,a,b]
            percent=100*delta.air/y.air
            np.testing.assert_allclose([percent,delta.nh4,delta.do],row[['air_pct','nh4_delta','do_delta']].to_numpy(float),atol=1e-8)
            ok.append(percent<=-1 and delta.nh4<=0 and delta.do<=0)
            assert row.passes==ok[-1]
        assert joint.loc[(a,b),w+'_'+t]==all(ok)
        if all(ok):
            wins[w,t].add((a,b))
stable=set.intersection(*wins.values())
assert stable==set(joint.index[joint.all_four])
for (a,b), row in routes.iterrows():
    assert (row.eligible,row.retained)==(len(wins[a,'early']),len(wins[a,'early'] & wins[b,'late']))
print('Verified 792 daily scores, 48 levels, 240 paired contrasts, all 30 joint rows and four transfer counts.')
