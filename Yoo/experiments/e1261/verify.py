"""Independent trace reconstruction for all paired comparisons and interaction rows."""
import csv

import numpy as np

from branches import experiment, out, worlds

root = experiment.root
def rows(name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))

op, iv, daily = [rows(n) for n in ('operations.csv','interaction.csv','daily.csv')]
assert (len(op), len(iv), len(daily)) == (18, 18, 540)
with np.load(root/'e1260/locked.npz') as lock:
    days = lock['days'][lock['blocks'] > 0]
    members = np.repeat(lock['blocks'] > 0, 5)
    for world in worlds:
        with np.load(root/'e1258'/f'{world}_A.npz') as orig, np.load(root/'e1260'/f'{world}.npz') as old, np.load(out/f'{world}.npz') as new:
            traces = dict(on_A=orig['trace'][members], on_H=old['trace'][members],
                          off_A=new['A'][members], off_H=new['H'][members])
        for trace in traces.values():
            np.testing.assert_array_equal(trace[:, :24], traces['on_A'][:, :24])
        def calc(trace):
            return np.stack((trace[:,:,0].sum(1)/4, np.count_nonzero(trace[:,:,1]>4,axis=1)*15,
                             np.count_nonzero(trace[:,:,2]>2,axis=1)*15),axis=1).reshape(-1,5,3).mean(1)
        for name in ('now_raw','now_learned','always_H'):
            take = (lock[f'{world}_{name}'][lock['blocks']>0].ravel() >= .5 if name != 'always_H'
                    else np.ones(members.sum(),dtype=bool))
            matched = {}
            for row in (r for r in op if r['method']==name and r['world']==world):
                mode = row['brake']
                path = traces[mode+'_A'].copy()
                path[take] = traces[mode+'_H'][take]
                base = calc(traces[row['reference']])
                delta = calc(path)-base
                expected = [float(row['delta_'+m]) for m in ('air_m3','nh4_minutes','do_minutes')]
                np.testing.assert_allclose(delta.mean(0), expected, atol=1e-9)
                saving = -100*delta[:,0].sum()/base[:,0].sum()
                np.testing.assert_allclose(saving, float(row['saving_pct']))
                assert (saving>=1 and np.all(delta.mean(0)[1:]<=0)) == (row['passed']=='True')
                if row['reference']==mode+'_A':
                    matched[mode]=delta
            interaction = matched['on'] - matched['off']
            sub = [r for r in daily if r['world']==world and r['method']==name]
            np.testing.assert_array_equal([r['day'] for r in sub], days)
            for i, key in enumerate(('air_m3','nh4_minutes','do_minutes')):
                np.testing.assert_allclose([float(r['interaction_'+key]) for r in sub],interaction[:,i],atol=1e-8)
                summary, = (r for r in iv if r['metric']==key and r['method']==name and r['world']==world)
                np.testing.assert_allclose(float(summary['interaction']),interaction[:,i].mean(),atol=1e-9)
print('18 operating contrasts, 18 interactions, 540 paired daily rows and all common prefixes verified')
