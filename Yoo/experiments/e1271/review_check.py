"""Reconstruct the changes in individual NH4 intervals from the saved paths."""
from pathlib import Path
import numpy as np

root = Path('/home/jio/fcsrl_src/results')
for world in ('v11', 'past148'):
    with np.load(root/'e1271'/f'{world}.npz') as z:
        day = z['day'][z['ids']//5]
        member = z['ids']%5
        event = z['event']
        dose = z['amount']
        traces = dict(zip(z['arms'], z['trace']))
    ref = traces['baseline']
    print(world, 'first slot fraction', dose[:, 0].sum()/dose.sum())
    for name in ('add_early', 'add_late'):
        tr = traces[name]
        assert np.all(tr[:, :, 0] >= ref[:, :, 0])
        start = event - (3 if name=='add_early' else 1)
        active = dose.sum(1)>0
        for i, t in enumerate(start):
            difference = tr[i,:,0]-ref[i,:,0]
            np.testing.assert_allclose(difference[t:t+2], dose[i], rtol=0, atol=1e-10)
            assert np.count_nonzero(difference[:t])+np.count_nonzero(difference[t+2:])==0
        nh = tr[:, :, 1]
        base = ref[:, :, 1]
        delta = nh-base
        gained = np.sum((nh>4)&(base<=4))
        lost = np.sum((nh<=4)&(base>4))
        print(name, 'new/lost, daily, high anytime/end', gained,lost, (gained-lost)*15/450,
              sum(delta.max(1)>.5),sum(delta[:,-1]>.5))
        idx=np.where(active)[0]
        print('first modified output median',np.median(delta[idx,start[idx]]))
    diff=15*((traces['add_early'][:,:,1]>4).sum(1)-(traces['add_late'][:,:,1]>4).sum(1))
    print('daily contributions', {d:diff[day==d].sum()/5 for d in np.unique(day) if diff[day==d].sum()})
    i=np.flatnonzero((day=='2021-06-18')&(member==3))[0]
    tr=traces['add_early'][i]
    e=event[i]
    print('case onset',e,'changed flow steps',np.where(tr[:,0]!=ref[i,:,0])[0],
          'levels',[(t,ref[i,t,:2],tr[t,:2]) for t in (e-3,e+12,94)])
    with np.load(root/'e1268'/f'{world}.npz') as z:
        mask=z['event']>=0
        paths=dict(zip(z['arms'],z['trace']))
        delta=paths['max16'][mask,-1,1]-paths['reference'][mask,-1,1]
        print('4h terminal median, high',np.median(delta),sum(delta>.5),len(delta))
