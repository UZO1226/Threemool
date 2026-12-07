"""Independent path, threshold, interval and deletion checks for published tables."""
from pathlib import Path
import csv
import os
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1267_OUT',root/'e1267'))
def read(f):
    with (out/f).open() as stream:
        return list(csv.DictReader(stream))

daily,contrasts,counts=map(read,['daily.csv','effects.csv','tightened.csv'])
assert [len(daily),len(contrasts),len(counts)]==[1260,36,16]
with np.load(root/'e1260/locked.npz') as z:
    dates=z['days'][23:]
    blocks=z['blocks'][23:]
rng=np.random.default_rng(0)
draw=np.concatenate([rng.choice(np.where(blocks==i)[0],(3000,int(sum(blocks==i)))) for i in range(1,5)],axis=1)
weight=np.stack([np.bincount(row,minlength=90)/90 for row in draw])
dates64=dates.astype('datetime64[D]')
wk=[]
for first in dates64:
    keep=(dates64<first)|(dates64>=first+np.timedelta64(7,'D'))
    if sum(keep)==83:
        wk.append(keep/83)
mat=np.vstack((np.ones(90)/90,weight,(1-np.eye(90))/89,wk))
def value(v,b,k):
    return 100*(v-b)/b if k==0 else v-b
for w in ('v11','past148'):
    arms={}
    for name in ('linked_A','full_A','full_M','joint_A','joint_M','mean_M','margin_M'):
        folder,source={'linked_A':(root/'e1258','A'),'full_A':(root/'e1265','full5'),
                       'full_M':(root/'e1265','full5_M')}.get(name,(out,name))
        with np.load(folder/f'{w}_{source}.npz') as z:
            t=z['trace'][-450:].reshape(90,5,95,-1)
            np.testing.assert_array_equal(z['day'][-90:],dates)
            if name=='joint_A':
                prefix=t[:,:,:24].copy()
                prefix_c=z['removed'][:,:24].copy()
            if name=='joint_M':
                np.testing.assert_array_equal(prefix,t[:,:,:24])
                np.testing.assert_array_equal(prefix_c,z['removed'][:,:24])
            if folder==out:
                np.testing.assert_array_equal(z['plant'],np.tile(np.arange(5),90))
                for j,stage in enumerate(('base','conflict')):
                    c=z['removed'][:,:,j].reshape(90,5,95)
                    row,=[r for r in counts if (r['world'],r['arm'],r['stage'])==(w,name,stage)]
                    actual=[int(row[s]) for s in ('candidates','episode_steps','episodes','days')]
                    np.testing.assert_array_equal(actual,[c.sum(),np.count_nonzero(c),c.max(2).astype(bool).sum(),
                                                          c.max((1,2)).astype(bool).sum()])
        d=np.column_stack((t[:,:,:,0].sum((1,2))/20,3*np.count_nonzero(t[:,:,:,1]>4,axis=(1,2)),
                           3*np.count_nonzero(t[:,:,:,2]>2,axis=(1,2))))
        rows=[r for r in daily if (r['world'],r['arm'])==(w,name)]
        np.testing.assert_array_equal(dates,[r['day'] for r in rows])
        np.testing.assert_allclose(d,[[float(r[s]) for s in ('air_m3','nh4_min','do_min')] for r in rows])
        arms[name]=mat@d
    for r in (r for r in contrasts if r['world']==w):
        k=('air_pct','nh4_min','do_min').index(r['metric'])
        d=value(arms[r['arm']][:,k],arms[r['ref']][:,k],k)
        assert int(r['weeks'])==len(wk)
        target=[d[0],*np.percentile(d[1:3001],[2.5,97.5]),min(d[3001:3091]),max(d[3001:3091]),
                min(d[3091:]),max(d[3091:])]
        np.testing.assert_allclose(target,[float(r[s]) for s in ('delta','low','high','one_lo','one_hi','week_lo','week_hi')],atol=1e-8)
    print(w,'daily paths, committee counts, identical prefix and all intervals verified',len(wk),'calendar weeks')
