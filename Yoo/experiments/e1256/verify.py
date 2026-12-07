"""Check frozen comparators, then compute paired day summaries and block intervals."""
from pathlib import Path
import csv
import sys
import numpy as np

out = Path(sys.argv[1])
root = Path('/home/jio/fcsrl_src/results')


def load(folder, world, arm):
    with np.load(folder/f'{world}_{arm}.npz') as data:
        return data['trace'], data['day']


def per_day(trace):
    air = trace[:,:,0].sum(axis=1)*.25
    nh = (trace[:,:,1]>4).sum(axis=1)*15
    do = (trace[:,:,2]>2).sum(axis=1)*15
    return np.column_stack((air,nh,do)).reshape(33,5,3).mean(axis=1)


rows = []
for world in ['v11','past148']:
    base, dates = load(root/'e1253',world,'A')
    metrics = {'A':per_day(base)}
    for arm in 'MELG':
        old, old_dates = load(root/'e1255',world,arm)
        new, new_dates = load(out,world,arm)
        np.testing.assert_array_equal(old_dates, dates)
        np.testing.assert_array_equal(new_dates, dates)
        assert new.shape == (165,95,5) and np.isfinite(new).all()
        if arm in 'MEL':
            np.testing.assert_array_equal(new[:,:,4],old[:,:,4])
        if arm=='M':
            np.testing.assert_array_equal(new,old)
        else:
            sp = new[:,:,4]
            pairs = sp[:,:88].reshape(165,11,2,4)
            assert np.all(pairs==pairs[:,:,:,:1]) and np.all(np.isin(sp,[3.2,3.5]))
            assert np.all((pairs[:,:,:,0]==3.5).sum(2)==1) and np.all(sp[:,88:]==3.2)
        metrics['old_'+arm] = per_day(old)
        metrics[arm] = per_day(new)
    for period,sl in [('early',slice(16)),('late',slice(16,None))]:
        for arm,ref in [(a,'old_'+a) for a in 'MELG']+[('G',a) for a in ['A','M','E','L']]:
            current, base = (metrics[a][sl] for a in (arm,ref))
            diff = current-base
            n = len(diff)
            starts = np.random.default_rng(0).integers(n,size=(10000,(n+3)//4))
            idx = ((starts[:,:,None]+np.arange(4))%n).reshape(10000,-1)[:,:n]
            lo, hi = np.quantile(diff[:,0][idx].mean(1),[.025,.975])
            delta,nh,do = diff.mean(0)
            saved = -100*delta/base[:,0].mean()
            excess = (metrics['old_'+arm][sl,0]-metrics['M'][sl,0]).mean()
            removed = -delta/excess if arm in 'EL' and excess>0 else None
            rows.append(dict(world=world,period=period,arm=arm,ref=ref,
                             volume=current[:,0].mean(),delta_air=delta,lo_air=lo,hi_air=hi,
                             saved_pct=saved,delta_nh4_min=nh,delta_do_min=do,
                             excess_removed=removed,mechanism_pass=None if removed is None else removed>=.5,
                             operating_pass=(saved>=1 and nh<=0 and do<=0)))
with (out/'scores.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('M matches all original channels exactly, fixed schedules agree, G allocations and dates verified.')
for r in rows:
    if r['excess_removed'] is not None or r['ref']=='A':
        print(r['world'],r['period'],r['arm'],r['ref'],*[round(r[k],4) for k in ('delta_air','saved_pct','delta_nh4_min','delta_do_min')],r['excess_removed'])
