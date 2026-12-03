"""Summarize entry, subsequent occupancy, and conditional signs on the archived replay."""
import numpy as np
from saturation import OUT, old

_, records = old.load_development(None)
for world in old.WORLDS:
    with np.load(OUT/f'{world}.npz') as z:
        x, delta, cap = z['features'], z['cap_native'], z['cap'].item()
        measured = np.stack([records[d]['state'][:,0] for d in z['day']])
        air = 1000 * x[:,:,14:19].sum(-1)
        low, high, top = np.quantile(air, [1/3, 2/3, .99])
        print(world,'air boundaries', low, high, top, 'negative fraction', (delta<0).mean(),
              'corr',np.corrcoef(air.ravel(),delta.ravel())[0,1])
        q33,q67 = np.quantile(air,[.33,.67])
        print('33/67 percentile and strict upper tail',q33,q67,[(int((delta[k]<0).sum()),int(k.sum())) for k in [air<=q33,(air>q33)&(air<=q67),air>q67,air>top]])
        for mask in [air<=low,(air>low)&(air<=high),air>high,air>=top]:
            print('negative / queries', int((delta[mask]<0).sum()),int(mask.sum()))
        hit = z['post']==cap
        idx = np.flatnonzero(hit.any(axis=1))
        t = hit[idx].argmax(axis=1)
        share = [hit[i,j:].mean() for i,j in zip(idx,t)]
        print('hit paths', len(idx), 'zero based first index quartiles',np.quantile(t,[.25,.5,.75]),
              'sim before',x[idx,t,0].mean(),'measured before and after',measured[idx,t].mean(),measured[idx,t+1].mean(),
              'mean occupancy including entry',np.mean(share),'with exit',sum(v<1 for v in share),
              'mean occupancy excluding entry', np.mean([hit[i,j+1:].mean() for i,j in zip(idx,t) if j+1<hit.shape[1]]))
        print('measurement max and count > 9.96672',measured.max(), (measured>9.96672).sum())
