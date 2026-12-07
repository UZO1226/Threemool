"""Recompute schedules, exposures, daily results and all contrasts independently."""
import csv
import numpy as np
from load_timing import dates, experiment, out, worlds, arms

def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

def actual_order(load,t):
    return load[:,t:t+4].sum(1)>=load[:,t+4:t+8].sum(1)

def recorded_load(days):
    # Multiply each matching flow and concentration, then convert grams to kilograms.
    return np.array([[q*nh/1000 for q,nh in rec['exo'][:,[0,4]]]
                     for rec in (experiment.records[d] for d in days)])

experiment.initialize()
fit,days=dates()[0][:23],dates()[0][23:]
ops=read('operations.csv')
dr=read('daily.csv')
contrasts=read('contrasts.csv')
assert (len(dr),len(ops),len(contrasts))==(1260,14,60)
for w in worlds:
    with np.load(experiment.root/'e1258'/f'{w}_A.npz') as b:
        ref=b['trace'][115:]
    stats={}
    for arm in ('A',*arms):
        if arm=='A':
            tr=ref
        else:
            with np.load(out/f'{w}_{arm}.npz') as z:
                tr=z['trace']
                load=recorded_load(days)
                np.testing.assert_array_equal(z['load'],load)
                np.testing.assert_array_equal(z['day'],days)
                train=recorded_load(fit)
                hits=0
                for j,t in enumerate(range(24,88,8)):
                    oracle=actual_order(load,t)
                    clock=actual_order(train,t).sum()>=12
                    assert clock==z['clock'][j]
                    target=tr[:,t:t+8,3]
                    if arm=='M':
                        assert (target==3.35).all()
                        continue
                    first=target[:,0]==3.2
                    assert (target[:,:4]==np.where(first,3.2,3.5)[:,None]).all()
                    assert (target[:,4:]==np.where(first,3.5,3.2)[:,None]).all()
                    if arm!='G':
                        expect={'oracle':oracle,'reverse':~oracle,'clock':np.full(90,clock),
                                'trend':actual_order(load,t-8)}[arm]
                        np.testing.assert_array_equal(first,np.repeat(expect,5))
                    hits+=(first==np.repeat(oracle,5)).sum()
                assert (tr[:,:24,3]==3.2).all() and (tr[:,88:,3]==3.2).all()
            np.testing.assert_array_equal(tr[:,:24,:3],ref[:,:24])
        dates_table=[row for row in dr if row['world']==w and row['arm']==arm]
        np.testing.assert_array_equal([row['day'] for row in dates_table],days)
        x=tr.reshape(90,5,95,-1)
        vals=np.stack((x[:,:,:,0].sum((1,2))/20,(x[:,:,:,1]>4).sum((1,2))*3,
                       (x[:,:,:,2]>2).sum((1,2))*3),axis=1)
        np.testing.assert_allclose(vals,[[float(row[k]) for k in ('air_m3','nh4_min','do_min')] for row in dates_table])
        stats[arm]=vals.mean(0)
        row=next(row for row in ops if row['world']==w and row['arm']==arm)
        np.testing.assert_allclose(stats[arm],[float(row[k]) for k in ('air_m3','nh4_min','do_min')])
        if arm not in ('A','M'):
            np.testing.assert_allclose(hits/(450*8),float(row['alignment']))
    for row in (row for row in contrasts if row['world']==w):
        a,b=stats[row['arm']],stats[row['ref']]
        delta=a-b
        saved=100*(1-a[0]/b[0])
        np.testing.assert_allclose([saved,*delta[1:]],[float(row[k]) for k in ('saved_pct','delta_nh4','delta_do')],atol=1e-8)
        assert (saved>=1 and max(delta[1:])<=0)==(row['joint_1pct']=='True')
        assert (max(delta)<=0 and min(delta)<0)==(row['dominates']=='True')
print('Verified both worlds, 12 executed arms, 14 operating rows, 60 contrasts and 1260 daily rows.')
