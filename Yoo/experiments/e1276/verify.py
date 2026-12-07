"""Reconstruct the two arms' PI and actuator updates and cross-check selection counts."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1276_OUT',root/'e1276'))
summary=pd.read_csv(out/'subsets.csv')
events=pd.read_csv(out/'events.csv')
for w in ('v11','past148'):
    with np.load(root/'e1275'/f'{w}_reachable.npz') as z:
        ref,lim=z['trace'],z['limits']
    with np.load(out/f'{w}.npz') as z:
        row,t=z['keys'].T
        paths,scores=z['paths'],z['scores']
    for k,trace in enumerate(paths):
        assert np.isfinite(trace).all()
        before,last=ref[row,t-2,0],ref[row,t-1,0]
        prev,now=[ref[row,t-j,1].astype(np.float32).astype(float) for j in (2,1)]
        internal=ref[row,t-1,5]
        for i in range(4):
            f,nh,do,cmd,prop,corrected,restore=trace[:,i].T
            inside=(t+i)<88
            horizon=np.maximum(1,np.ceil((lim[1]-last)/lim[2]))
            switch=inside & (k==0) & (now+horizon*np.maximum(now-prev,0)>=4)
            np.testing.assert_array_equal(restore,switch)
            target=np.where(inside & ~switch,3.35,3.2)
            inc=4000*(now-prev)+1600*(now-target)
            np.testing.assert_allclose(prop,np.clip(internal+inc,0,9000),atol=1e-8,rtol=0)
            lo=np.maximum(lim[0],last-lim[3]); hi=np.minimum(lim[1],last+lim[2])
            lo=np.where(last-before>lim[4]+1e-9,np.maximum(lo,last-lim[4]),lo)
            hi=np.where(before-last>lim[5]+1e-9,np.minimum(hi,last+lim[5]),hi)
            np.testing.assert_allclose(f,np.clip(cmd,lo,hi),atol=1e-8,rtol=0)
            np.testing.assert_allclose(corrected,np.clip(prop+(f-cmd),0,9000),atol=1e-8,rtol=0)
            before,last,prev,now,internal=last,f,now,nh.astype(np.float32).astype(float),corrected
    delta=np.diff(paths[:,:,:,:3],axis=0)[0]
    air=-delta[:,:,0].sum(1)*.25
    nh4=15*((paths[0,:,:,1]>4).sum(1)-(paths[1,:,:,1]>4).sum(1))
    do=15*((paths[0,:,:,2]>2).sum(1)-(paths[1,:,:,2]>2).sum(1))
    f=paths[:,:,0,0]
    proposal=(scores[:,0]+1)*4500
    # Compare in flow units, converting only once. Algebraic ties choose neither.
    y=np.abs(f[0]-proposal)<np.abs(f[1]-proposal)
    l=(scores[:,1]<scores[:,3]) & (scores[:,2]<=scores[:,4])
    for name,subset in [('all',np.ones_like(y)),('joint',y&l),('rest',~(y&l)),('yoo',y),('lee',l)]:
        tab=summary[(summary.world==w)&(summary.selection==name)].set_index('metric')
        assert (tab.n==subset.sum()).all()
        if subset.any():
            np.testing.assert_allclose(tab.loc[['air','nh4','do'],'delta'],
                                       [m[subset].mean() for m in (air,nh4,do)],atol=1e-9)
    p,s=(paths[:,:,:,1]>4).any(2)
    tab=events[events.world==w].iloc[0]
    assert [sum((~p)&s),sum(p&(~s)),sum(s&p),sum((~s)&(~p))]==[tab.prevented,tab.induced,tab.both,tab.neither]
    print(w,'both arms verified, paired counts, selector masks and mean effects match')
