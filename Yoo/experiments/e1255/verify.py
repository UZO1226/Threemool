"""Recompute the daily outcomes and inspect each two-hour allocation in raw paths."""
import csv
from pathlib import Path
import sys
import numpy as np

out=Path(sys.argv[1])
rows=list(csv.DictReader((out/'scores.csv').open()))
assert len(rows)==36
counts=[]
for world in ('v11','past148'):
    with np.load(out.parent/'e1252'/f'{world}.npz') as d:
        arms={'A':d['A']}
    for arm in 'GYELM':
        with np.load(out/f'{world}_{arm}.npz') as d:
            trace=d['trace']
        arms[arm]=trace
        sp=trace[:,:,4]
        expected=3.2+.3*44/95
        np.testing.assert_allclose(sp.mean(1),expected,rtol=0,atol=1e-12)
        if arm=='M':
            np.testing.assert_allclose(sp,expected,rtol=0,atol=1e-12)
        else:
            assert np.all(sp[:,88:]==3.2)
            pairs=sp[:,:88].reshape(len(sp),11,2,4)
            assert np.all(pairs==pairs[:,:,:,:1])
            high=pairs[:,:,:,0]==3.5
            assert np.all(high.sum(2)==1) and np.all(np.isin(sp,[3.2,3.5]))
            if arm in 'EL':
                assert np.all(high[:,:,0]==(arm=='E'))
            for period,sl in [('early',slice(0,80)),('late',slice(80,None))]:
                first=high[sl,:,0]
                counts.append(dict(world=world,period=period,arm=arm,
                                   first_hour=int(first.sum()),pairs=first.size))
    for row in (r for r in rows if r['world']==world):
        s=slice(0,80) if row['period']=='early' else slice(80,None)
        a,b=(arms[row[k]][s] for k in ('arm','ref'))
        delta=[15*(np.count_nonzero(a[:,:,j]>v)-np.count_nonzero(b[:,:,j]>v))/len(a)
               for j,v in [(1,4),(2,2)]]
        saving=100*(1-a[:,:,0].sum()/b[:,:,0].sum())
        np.testing.assert_allclose([saving,*delta],[float(row[k]) for k in ('saved_pct','nh4_delta','do_delta')],atol=1e-9,rtol=0)
        assert (saving>=1 and max(delta)<=0)==(row['passed']=='True')
with (out/'timing_counts.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(counts[0]))
    writer.writeheader()
    writer.writerows(counts)
print('Verified ten simulated arms, all allocations, identical nominal target exposure and 36 contrasts.')
