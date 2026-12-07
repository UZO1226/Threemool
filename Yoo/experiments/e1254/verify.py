import csv
from pathlib import Path
import sys

import numpy as np

out=Path(sys.argv[1])
rows=list(csv.DictReader((out/'scores.csv').open()))
assert len(rows)==20
for world in ['v11','past148']:
    arms={}
    with np.load(out.parent/'e1252'/f'{world}.npz') as d:
        arms['A']=d['A']
    for arm in 'FGP':
        with np.load(out/f'{world}_{arm}.npz') as d:
            t=d['trace']
            arms[arm]=t
            np.testing.assert_array_equal(t[:,:,0],(1+t[:,:,6])*4500)
            assert np.all(t[:,:,4]<=t[:,:,3]) and np.all(t[:,:,4]>=t[:,:,3]-.2500000001)
            assert not np.any((t[:,:,5]>0)&(t[:,:,4]>=t[:,:,3]))
            if arm=='F':
                np.testing.assert_array_equal(t[:,:,4]<t[:,:,3],t[:,:,5].astype(bool))
            if arm=='P':
                np.testing.assert_array_equal(t[:,:,4],np.maximum(-1,t[:,:,3]-.25))
            assert np.all(np.logical_or(t[:,:,5]==0,t[:,:,5]==1))
    for row in (r for r in rows if r['world']==world):
        s=slice(0,80) if row['period']=='early' else slice(80,None)
        a,b=(arms[row[k]][s] for k in ('arm','ref'))
        assert int(row['accepted'])==int(a[:,:,5].sum())
        assert int(row['available'])==np.count_nonzero(a[:,:,4]<a[:,:,3])
        nh,do=[15*(np.count_nonzero(a[:,:,j]>v)-np.count_nonzero(b[:,:,j]>v))/len(a) for j,v in [(1,4),(2,2)]]
        saved=100*(1-a[:,:,0].sum()/b[:,:,0].sum())
        np.testing.assert_allclose([saved,nh,do],[float(row[k]) for k in ('saved_pct','nh4_min','do_min')],rtol=0,atol=1e-9)
        assert (saved>=1 and nh<=0 and do<=0)==(row['passed']=='True')
print('Six complete arms, actuator units, eligibility and twenty aggregate contrasts verified.')
