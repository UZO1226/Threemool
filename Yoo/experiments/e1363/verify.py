"""Recompute event locations using threshold margins for each individual sensor."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1363')
out = parser.parse_args().out
raw = np.load(root/'e1287/inputs.npz')
lookup = dict(zip(raw['days'],raw['state']))
old = pd.read_csv(root/'e1362/daily.csv').set_index(['fold','date','mode','method','metric']).value
d = pd.read_csv(out/'daily.csv').set_index(['fold','date','mode','target','term','metric']).value
assert len(d)==2376 and d.index.is_unique
for f in range(3):
    source = np.load(root/f'e1362/fold{f}.npz')
    archive = np.load(out/f'fold{f}.npz')
    np.testing.assert_equal(archive['dates'],source['dates'])
    np.testing.assert_equal(archive['t'],np.arange(8,92))
    for key,expected in [('bases',['N','C','O']),('responses',['N','C']),('targets',['DO','NH4']),('modes',['FF','LL'])]:
        np.testing.assert_equal(archive[key],expected)
    paths = source['paths']
    events = archive['flips']
    times = np.arange(8,92)[:,None]+np.arange(1,5)
    for j,date in enumerate(archive['dates']):
        for m,mode in enumerate(['FF','LL']):
            pairs = paths[m,:2,j]
            for k,(label,sensors,threshold,short) in enumerate([('DO',[2,3,4],2,'do'),('NH4',[0],4,'nh')]):
                values = {}
                series = d.loc[f,date,mode,label]
                for i,b in enumerate('NCO'):
                    factual = (lookup[date][times] if b=='O' else pairs[i,0])[...,sensors]
                    for l,v in enumerate('NC'):
                        delta = (pairs[l,1]-pairs[l,0])[...,sensors]
                        # Higher precision comparison avoids treating a rounded sum at the boundary as evidence.
                        cut = (delta.astype(np.longdouble) > threshold-factual.astype(np.longdouble)).any(-1)
                        log = (factual>threshold).any(-1)
                        diff = cut.astype(int)-log
                        np.testing.assert_equal(diff,events[m,i,l,j,...,k])
                        pos,neg = cut[~log].sum(),log[~cut].sum()
                        name=b+v
                        values[name]=15*(int(pos)-int(neg))/84
                        for key,val in [('minutes',values[name]),('cut_only',pos),('log_only',neg)]:
                            np.testing.assert_allclose(series.loc[name,key],val,atol=1e-12)
                        if i==l:
                            np.testing.assert_allclose(values[name],old.loc[f,date,mode,('none','recent')[i],short+'_min'],atol=1e-12)
                contrib=np.zeros(2)
                for seq in permutations(range(2)):
                    state=['N','N']
                    for choice in seq:
                        prior=values[''.join(state)]
                        state[choice]='C'
                        contrib[choice]+=(values[''.join(state)]-prior)/2
                for key,val in zip(['level','response','level_minus_response','interaction'],
                    [*contrib,contrib[0]-contrib[1],values['CC']-values['CN']-values['NC']+values['NN']]):
                    np.testing.assert_allclose(series.loc[key,'minutes'],val,atol=1e-12)
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
tab=pd.read_csv(out/'intervals.csv')
assert len(tab)==40 and not tab.duplicated(['mode','target','term']).any()
for row in tab.itertuples():
    v=d.xs((row.mode,row.target,row.term,'minutes'),level=('mode','target','term','metric')).sort_index().values.reshape(3,9)
    draws=sum(v[f,(starts[:,f]+h)%9].sum(1) for f in range(3) for h in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[v.mean(),*np.quantile(draws,[.025,.975])],atol=1e-12)
print('Verified event locations, diagonal comparisons, both orders of attribution, 2376 daily cells and 40 intervals.')
