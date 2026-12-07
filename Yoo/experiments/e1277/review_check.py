"""Recount the independent review's conditional diagnostics from actuator paths."""
from pathlib import Path
import numpy as np

root = Path('/home/jio/fcsrl_src/results')
for world in ('v11','past148'):
    with np.load(root/'e1277'/f'{world}.npz') as z:
        p,s,r = z['paths']
        row,t = z['keys'].T
    with np.load(root/'e1275'/f'{world}_reachable.npz') as z:
        previous = z['trace'][row,t-1,0]
    with np.load(root/'e1272'/f'{world}.npz') as z:
        air = z['air']
    print(world)
    first = (s[:,:4,1]>4).any(1)
    gap = r[:,:4,0]-s[:,:4,0]
    for mask in (first,~first):
        extra = gap[mask].sum(1)/4
        print('first-hour S stratum size, identical, mean extra m3, median',mask.sum(),
              np.all(abs(gap[mask])<1e-7,axis=1).sum(),extra.mean(),np.median(extra))
    pe,se,re = [(arm[:,:,1]>4).any(1) for arm in (p,s,r)]
    print('safe P count, P and R median trough',sum(~pe),*[np.median(a[~pe,:,1].min(1)) for a in (p,r)])
    induced = ~pe & re
    first_index = (r[induced,:,1]>4).argmax(1)
    delta = r[induced,:,0]-p[induced,:,0]
    print('R only, 1-based onset histogram',np.bincount(first_index+1,minlength=13))
    print('mean flow delta at onset, at transitions 7/8',delta[np.arange(len(delta)),first_index].mean(),delta[:,6:8].mean(0))
    max_rise = [(air[:,h:]-air[:,:-h]).max() for h in (1,2,3,4)]
    rise = r[:,3,0]-previous
    print('recorded max rises, R median and fraction above 4-step limit',max_rise,np.median(rise),np.mean(rise>max_rise[-1]))
    print('P-S prevented/induced',sum(se & ~pe),sum(pe & ~se))
    print('two violations summed R-P minutes',15*sum(((r[:,:,k]>lim).sum()-(p[:,:,k]>lim).sum())/len(p) for k,lim in ((1,4),(2,2))))
    print('shield reduced / raised initial R offer',[(sign*(r[:,:4,3]-r[:,:4,7])>1e-3).mean() for sign in (-1,1)])
    print('overlapping prior starts',sum(np.sum(np.diff(np.sort(t[row==key]))<12) for key in np.unique(row)))
