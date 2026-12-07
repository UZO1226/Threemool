"""Recount the review diagnostics from archived three-hour trajectories."""
from pathlib import Path
from itertools import product
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
for w in ('v11','past148'):
    with np.load(root/'e1277'/f'{w}.npz') as z:
        p,s,r=z['paths']
        row,t=z['keys'].T
    with np.load(root/'e1275'/f'{w}_reachable.npz') as z:
        pre,prev=z['trace'][row,t-1],z['trace'][row,t-2]
    train=row//5<45
    a=np.array([v[:,:,0].sum(1)/4 for v in (p,s,r)])
    q=np.array([np.stack([(v[:,:,1]>4).sum(1),(v[:,:,2]>2).sum(1)],axis=-1) for v in (p,s,r)])
    print(w,'S NH4 delta train/test',*[15*(q[1,m,0]-q[0,m,0]).sum() for m in (train,~train)])
    x=np.stack((pre[:,1],pre[:,2],pre[:,0],pre[:,1]-prev[:,1],pre[:,0]-prev[:,0]),axis=1)[train]
    v=q[:,train]
    ref=v[0].sum(0)
    feasible=sum(np.all(total<=ref) for total in v.sum(1))
    n=3
    for col in x.T:
        for threshold in np.unique(np.percentile(col,[25,50,75])):
            m=col<=threshold
            if not m.all() and m.any():
                for l,h in product(range(3),repeat=2):
                    if l!=h:
                        n+=1
                        feasible+=int(np.all(v[l,m].sum(0)+v[h,~m].sum(0)<=ref))
    test=~train
    av=a[:,test]
    cost=np.where((q[:,test]<=q[0,test]).all(2),av,np.inf)
    winner=cost.argmin(0)
    delta=av[1]-av[0]
    sel=winner==2
    idx=np.lexsort((t[test],row[test]))
    ov=(np.diff(row[test][idx])==0)&(np.diff(t[test][idx])<12)
    print('sensor feasible/total',feasible,n,'S less/more',sum(delta<-1e-9),sum(delta>1e-9),
          'R picks, first hour and total change',sum(sel),(r[test][sel,:4,0]-p[test][sel,:4,0]).sum(1).mean()/4,
          (av[2]-av[0])[sel].mean(),'overlap/changed',sum(ov),sum(ov&(np.diff(winner[idx])!=0)),
          'P/S hindsight air pct',100*(cost[:2].min(0).sum()/av[0].sum()-1))
