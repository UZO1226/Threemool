"""Recompute the review's calibration, saturation and within-controller contrasts."""
from pathlib import Path
import numpy as np
root=Path('/home/jio/fcsrl_src/results')
with np.load(root/'e1272/v11.npz') as z:
    air=z['air']
with np.load(root/'e1273/v11_none.npz') as z:
    lo,hi,up,down,pk,tr=z['limits']
viol=np.zeros_like(air,bool)
d=np.diff(air)
for mask,start in [(air<lo,0),(air>hi,0),(d>up,1),(-d>down,1),
                   (np.minimum(d[:,:-1],-d[:,1:])>pk,1),(np.minimum(-d[:,:-1],d[:,1:])>tr,1)]:
    print('measured count/eligible',mask.sum(),mask.size,'days',mask.any(1).sum())
    viol[:,start:start+mask.shape[1]]|=mask
print('union dates',viol.any(1).sum())
with np.load(root/'e1260/locked.npz') as z:
    blocks=z['blocks'][23:]
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.where(blocks==b)[0]]])
for w in ['v11','past148']:
    daily={}
    for c in ['none','full5','full5_M','linked_A']:
        with np.load(root/'e1273'/f'{w}_{c}.npz') as z:
            paths=z['trace']
            dates=z['days']
        a,nh,do,cmd=paths.transpose(3,0,1,2)
        nhmin=(nh>4).sum(2).reshape(3,90,5).mean(2)*15
        daily[c]=nhmin
        change=nhmin[2]-nhmin[0]
        vol=a.sum(2).reshape(3,90,5).mean(2)/4
        boot=100*(vol[1][draw].mean(1)/vol[0][draw].mean(1)-1)
        print(w,c,'NH full-free',change.mean(),np.percentile(change[draw].mean(1),[2.5,97.5]),
              'July16',change[dates=='2021-07-16'],'floor-free air%',100*(vol[1].mean()/vol[0].mean()-1),
              np.percentile(boot,[2.5,97.5]),'zero%',100*(a[0]==0).mean())
        if c=='full5_M':
            high=nh[2]>4
            print('cut when NH>4',((cmd[2]-a[2])[high]>1e-8).sum(),high.sum(),
                  'median applied at 9000',np.median(a[2][cmd[2]==9000]))
    dif=daily['full5_M'][1]-daily['full5'][1]
    print(w,'floor M-A NH',dif.mean(),sum(dif>0),sum(dif<0))
