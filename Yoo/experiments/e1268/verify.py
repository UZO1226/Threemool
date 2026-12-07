"""Reconstruct event masks, applied schedules and published effects from raw paths."""
from pathlib import Path
import csv
import os
import numpy as np
root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1268_OUT',root/'e1268'))
def read(f):
    with (out/f).open() as s:
        return list(csv.DictReader(s))
daily,ops,counts,byday=map(read,['daily.csv','operations.csv','grid_counts.csv','grid_daily.csv'])
assert tuple(map(len,(daily,ops,counts,byday)))==(1260,14,6,540)
with np.load(root/'e1260/locked.npz') as z:
    dates=z['days'][23:]
    blocks=z['blocks'][23:]
rng=np.random.default_rng(0)
draws=np.column_stack([rng.choice(np.where(blocks==j)[0],(3000,sum(blocks==j))) for j in range(1,5)])
weights=np.array([np.bincount(x,minlength=90) for x in draws])
for w in ('v11','past148'):
    with np.load(out/f'{w}.npz') as z:
        ev,idx,trial,tr,initial,arms=[z[k] for k in ['event','index','levels','trace','initial','arms']]
        np.testing.assert_array_equal(z['day'],dates)
        np.testing.assert_array_equal(z['plant'],np.tile(np.arange(5),90))
        np.testing.assert_array_equal(z['grid'],np.arange(37)*250)
    with np.load(root/'e1265'/f'{w}_full5_M.npz') as z:
        np.testing.assert_array_equal(tr[0],z['trace'][:,:,:3])
    a=tr[0]
    prev=np.column_stack((initial,a[:,:-1,1]))
    np.testing.assert_array_equal(idx,np.argwhere((a[:,:,1]>4).T)[:,::-1])
    ep,t=idx.T
    np.testing.assert_array_equal(trial[:,-1],a[ep,t,1:])
    for label in ('all','new','ongoing'):
        phase={'all':np.ones(len(ep),bool),'new':prev[ep,t]<=4,'ongoing':prev[ep,t]>4}[label]
        good=trial[:,:37,0]<=4
        ok=(good&(trial[:,:37,1]<=2)).any(1)
        columns=[phase,phase&~good.any(1),phase&good.any(1)&~ok,phase&ok,phase&~good[:,36]]
        nums=np.stack([np.histogram(ep[c],bins=np.arange(91)*5)[0] for c in columns],axis=1)
        keys=('total','no_nh','nh_only','both','max_fails')
        records=[r for r in byday if (r['world'],r['phase'])==(w,label)]
        np.testing.assert_array_equal(nums,[[int(r[k]) for k in keys] for r in records])
        r,=[r for r in counts if (r['world'],r['phase'])==(w,label)]
        np.testing.assert_array_equal(nums.sum(0),[int(r[k]) for k in keys])
        bootstrap=weights@nums
        use=bootstrap[:,0]>0
        np.testing.assert_allclose(np.percentile(100*bootstrap[use,1]/bootstrap[use,0],[2.5,97.5]),
                                   [float(r['low']),float(r['high'])])
    for i in range(450):
        times=np.where((a[i,15:91,1]>4)&(prev[i,15:91]<=4))[0]+15
        onset=times[0] if len(times) else -1
        assert onset==ev[i]
        for j,arm in enumerate(arms):
            want=a[i,:,0].copy()
            if arm=='maxday':
                want.fill(9000)
            elif onset>=0:
                if arm.startswith('max'):
                    h=int(arm[3:])
                    want[onset-h+1:onset+1]=9000
                if arm in ('advance','extra'):
                    for first in range(onset-3,onset+1):
                        transferred=min(1000,9000-want[first],want[first+4])
                        want[first]+=transferred
                        if arm=='advance':
                            want[first+4]-=transferred
            np.testing.assert_array_equal(want,tr[j,i,:,0])
        end=ev[i]+1 if ev[i]>=0 else 95
        np.testing.assert_array_equal(tr[4,i,:end],tr[5,i,:end])
    np.testing.assert_allclose(tr[4,:,:,0].sum(1)/4,a[:,:,0].sum(1)/4,atol=1e-8,rtol=0)
    for j,arm in enumerate(arms):
        x=tr[j].reshape(90,5,95,3)
        v=np.column_stack((x[:,:,:,0].sum((1,2))/20,3*np.sum(x[:,:,:,1]>4,(1,2)),3*np.sum(x[:,:,:,2]>2,(1,2))))
        if j==0:base=v.copy()
        rr=[r for r in daily if (r['world'],r['arm'])==(w,arm)]
        keys=('air_m3','nh4_min','do_min')
        np.testing.assert_allclose(v,[[float(r[k]) for k in keys] for r in rr])
        r,=[r for r in ops if (r['world'],r['arm'])==(w,arm)]
        eligible=np.where(ev>=0)[0]
        assert int(r['prevented'])==sum(tr[j,eligible,ev[eligible],1]<=4)
        diff=v-base
        for k,col in enumerate(keys):
            np.testing.assert_allclose([v[:,k].mean(),diff[:,k].mean(),*np.percentile(weights@diff[:,k]/90,[2.5,97.5])],
                  [float(r[p+col]) for p in ('','delta_','low_','high_')],atol=1e-8)
    print(w,'all event, schedule, grid, volume, date pairs and interval checks passed')
