"""Rebuild support counts, selected origins and reported errors from source arrays."""
import numpy as np
import pandas as pd
from report import out,root

effects = pd.read_csv(out/'effects.csv')
daily = pd.read_csv(out/'daily.csv')
support = pd.read_csv(out/'support.csv')
for world in ('v11','past148'):
    with np.load(out/f'{world}.npz') as z:
        rows = daily[(daily.world==world)&(daily.h==12)].set_index('day').loc[z['days']]
        all_peaks = np.maximum(0,z['air'][:,1:-1]-np.maximum(z['air'][:,:-2],z['air'][:,2:]))
        np.testing.assert_allclose(rows.peak,all_peaks[:,:83].max(1))
        np.testing.assert_array_equal(rows.start,all_peaks[:,:83].argmax(1)+1)
        np.testing.assert_allclose(rows.actual,z['truth'][:,-1])
        np.testing.assert_allclose(rows.persist,z['truth'][:,0])
        for method in ('recorded','masked'):
            np.testing.assert_allclose(rows[method],z[method][:,:,-1].sum(1)/5)
        for (h,subset),eff in effects[effects.world==world].groupby(['h','subset']):
            recs=daily[(daily.world==world)&(daily.h==h)]
            recs=recs[recs.peak>=500] if subset=='main' else recs[recs.peak>0]
            for e in eff.itertuples():
                errors=recs[e.method]-recs.actual
                assert len(recs)==e.days
                np.testing.assert_allclose([abs(errors).mean(),errors.mean()],[e.mae,e.bias],atol=1e-12)
        for s in support[support.world==world].itertuples():
            assert (rows.peak>=s.peak).sum()==s.days_at_least
            assert (rows.loc[s.day,'peak']>=s.peak)==s.same_day
        # Check the unrestricted intra-day peak for interpreting the horizon restriction.
        print(world,'3h-eligible and all interior maxima',rows.peak.max(),all_peaks.max())
    with np.load(root/'e1271'/f'{world}.npz') as z:
        tr=z['trace'][3]
        ref=z['trace'][0]
        for i in np.flatnonzero(z['amount'].sum(1)>0):
            d=z['day'][z['ids'][i]//5]
            member=z['ids'][i]%5
            s=support[(support.world==world)&(support.day==d)&(support.member==member)].iloc[0]
            t=z['event'][i]-3
            p=tr[i,t,0]-max(tr[i,t-1,0],tr[i,t+1,0])
            np.testing.assert_allclose(s.peak,max(0,p))
            np.testing.assert_allclose(s.nh4_rise,max(tr[i,:,1]-ref[i,:,1]))
print('all verified')
