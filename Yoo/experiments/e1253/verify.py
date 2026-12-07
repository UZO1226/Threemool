"""Independent integration from individual trajectory arrays."""
from pathlib import Path
import csv
import sys

import numpy as np

out=Path(sys.argv[1])
prior=Path('/home/jio/fcsrl_src/results/e1252')
with (out/'scores.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==12
for world in ('v11','past148'):
    with np.load(prior/f'{world}.npz') as old:
        arms={k:old[k] for k in ('A','Y','B')}
    for k in ('A','T'):
        with np.load(out/f'{world}_{k}.npz') as d:
            tr=d['trace']
            if k=='A':
                np.testing.assert_array_equal(arms['A'],tr[:,:,:3])
            arms[k]=tr
    for row in (r for r in rows if r['world']==world):
        sl=slice(None,80) if row['period']=='early' else slice(80,None)
        x,y=(arms[row[name]][sl] for name in ('arm','ref'))
        sav=100*(1-x[:,:,0].sum()/y[:,:,0].sum())
        vals=[sav]+[15*(np.count_nonzero(x[:,:,i]>s)-np.count_nonzero(y[:,:,i]>s))/len(x) for i,s in [(1,4),(2,2)]]
        for k in ('A','T'):
            t=arms[k][sl]
            v=abs(t[:,:,0]-t[:,:,3]).sum()*.25/len(t)
            np.testing.assert_allclose(v,float(row['abs_correction_'+k]))
        np.testing.assert_allclose(vals,[float(row[k]) for k in ['air_saving_pct','nh4_delta_min','do_delta_min']],atol=1e-9,rtol=0)
        assert (vals[0]>=1 and vals[1]<=0 and vals[2]<=0)==(row['passed']=='True')
print('Verified twelve contrasts, original PI paths, and absolute actuator corrections.')
