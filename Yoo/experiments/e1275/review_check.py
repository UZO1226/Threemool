"""Audit the first restoration, event windows and paired daily differences from trajectories."""
from pathlib import Path
import numpy as np
root = Path('/home/jio/fcsrl_src/results')
for w in ('v11','past148'):
    def load(exp,name):
        with np.load(root/exp/f'{w}_{name}.npz') as z:
            return z['trace'],z['limits'],z['day']
    m,lim,days = load('e1274','full5_M_track')
    a = load('e1274','full5_track')[0]
    def minutes(z):
        return 15*(z[:,:,1]>4).sum(1).reshape(-1,5).mean(1)
    for arm in ('reachable','one','shift'):
        c = load('e1275',arm)[0]
        rows,t = np.nonzero(c[:,:,6])
        n=c[rows,t-1,1]
        under=n<4
        hit=(c[rows[:,None],t[:,None]+np.arange(4),1]>4).any(1)
        print(w,arm,'alerts hit/under, at floor %, excess air per restore',
              (hit & under).sum(),under.sum(),100*np.isclose(c[rows,t,0],lim[0],atol=1e-6,rtol=0).mean(),
              (c[:,:,0]-m[:,:,0]).sum()/4/len(t))
        delta=minutes(c)-minutes(m)
        print('vs M air %, NH4 sum / July 15 / mean',100*(c[:,:,0].mean()/m[:,:,0].mean()-1),
              delta.sum(),delta[days=='2021-07-15'],delta.mean())
        if arm=='reachable':
            idx=np.unique(rows,return_index=True)[1]
            i,j=rows[idx],t[idx]
            print('first proposal +240 fraction',np.isclose(c[i,j,4]-m[i,j,4],240,rtol=0,atol=1e-6).mean(),
                  'first five mean flow deltas', (c[i[:,None],j[:,None]+np.arange(5),0]-m[i[:,None],j[:,None]+np.arange(5),0]).mean(0))
            delta=minutes(c)-minutes(a)
            print('vs A sum and July 10',delta.sum(),delta[days=='2021-07-10'])
    # G is indexed by the commanded transition, which starts after the preceding measurement.
    nh=m[:,:,1].astype(np.float32).astype(float)
    g=np.zeros(nh.shape,bool)
    look=np.maximum(1,np.ceil((lim[1]-m[:,23:87,0])/lim[2]))
    g[:,24:88]=nh[:,23:87]+look*np.maximum(0,nh[:,23:87]-nh[:,22:86])>=4
    i,j=np.nonzero((m[:,32:88,1]>4)&(m[:,31:87,1]<=4))
    j+=32
    length=[next((s for s in range(65) if not g[p,t-s]),65) for p,t in zip(i,j)]
    print(w,'onsets and lead counts 0,1,2,3,4+',len(i),np.bincount(np.minimum(length,4),minlength=5))
