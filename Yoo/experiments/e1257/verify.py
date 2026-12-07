"""Independently sum selected per-date source traces and fresh late rollouts."""
import csv
import json
from itertools import product
from pathlib import Path
import sys
import numpy as np

import select_controller as protocol

out=Path(sys.argv[1])
_,records=protocol.experiment.load_development(None)
lock=json.loads((out/'selection.json').read_text())
grids=list(csv.DictReader((out/'grid.csv').open()))
scores=list(csv.DictReader((out/'scores.csv').open()))
assert len(grids)==64 and len(scores)==48
for world in ('past148','v11'):
    with np.load(protocol.root/'e1252'/f'{world}.npz') as archive:
        dates=archive['day']
        raw={a:archive[a] for a in 'AYB'}
    with np.load(protocol.root/'e1256'/f'{world}_M.npz') as archive:
        np.testing.assert_array_equal(archive['day'],dates)
        raw['M']=archive['trace'][:,:,:3]
    np.testing.assert_array_equal(lock['fit_dates'],dates[:16])
    for period,indices in [('early',range(16)),('late',range(16,33))]:
        table={}
        for low,high in product('AMYB',repeat=2):
            total=np.zeros(3)
            for day in indices:
                k=high if np.float32(records[dates[day]]['state'][0,0])>4 else low
                trace=raw[k][5*day:5*(day+1)]
                total+=np.array([trace[:,:,0].sum()*.25,(trace[:,:,1]>4).sum()*15,(trace[:,:,2]>2).sum()*15])
            table[low+high]=np.asarray(total)/len(indices)/5
        def check(row,k,ref):
            x,y=table[k],table[ref]
            values=[100*(1-x[0]/y[0]),x[1]-y[1],x[2]-y[2]]
            np.testing.assert_allclose(values,[float(row[c]) for c in ('saved_pct','nh4_delta','do_delta')],atol=1e-8,rtol=0)
            if 'passed' in row:
                assert (values[0]>=1-1e-8 and max(values[1:])<=1e-8)==(row['passed']=='True')
        for r in grids:
            if (r['world'],r['period'])==(world,period):
                check(r,r['low']+r['high'],'AA')
        for r in scores:
            if (r['world'],r['period'])==(world,period):
                policy=''.join(lock['rules'][r['family']])
                ref='AA' if r['ref']=='A' else ''.join(lock['rules'][r['ref']])
                check(r,policy,ref)
    with np.load(out/f'replay_{world}.npz') as a:
        np.testing.assert_array_equal(a['days'],dates[16:])
        rule=lock['rules']['full']
        for n,day in enumerate(dates[16:]):
            arm=rule[int(np.float32(records[day]['state'][0,0])>4)]
            sl=slice(5*n,5*n+5)
            np.testing.assert_array_equal(a['controller'][sl],np.full(5,protocol.arms.index(arm)))
            np.testing.assert_allclose(a['trace'][sl],raw[arm][80+5*n:85+5*n],atol=1e-6,rtol=0)
print('Verified all 64 rule-period-world outcomes, 48 locked comparisons, and 170 fresh late paths.')
