"""Check action ranges and the decomposition of archived closed-loop air differences."""
from pathlib import Path
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
def peaks(a):
    return np.maximum(0,a[:,1:-1]-np.maximum(a[:,:-2],a[:,2:]))

for w in ('v11','past148'):
    with np.load(root/'e1272'/f'{w}.npz') as z:
        air=z['air']
        low,high=air.min(),air.max()
        edge=np.abs(np.diff(air)).max()
        cap=peaks(air).max()
        print(w,'measured min,p01,median,p99,max',np.percentile(air,[0,1,50,99,100]))
        print('abs change min,median,p99,max',np.percentile(abs(np.diff(air)),[0,50,99,100]),
              'peak/trough',cap,peaks(-air).max())
        truth=z['truth']
        rec=z['recorded'][:,:,-1].mean(1)
        mask=z['masked'][:,:,-1].mean(1)
        ix=z['levels']>=500
        print('three dates, initial and terminal, error differences',list(zip(z['days'][ix],truth[ix,0],truth[ix,-1],(abs(rec-truth[:,-1])-abs(mask-truth[:,-1]))[ix])))
        ix=truth[:,[0,-1]].max(1)>3
        print('higher NH',sum(ix),abs(rec-truth[:,-1])[ix].mean(),abs(truth[:,0]-truth[:,-1])[ix].mean())
    with np.load(root/'e1271'/f'{w}.npz') as z:
        orig,early=z['trace'][0],z['trace'][3]
        amp=peaks(early[:,:,0])[np.arange(len(early)),z['event']-4]
        active=z['amount'].sum(1)>0
        up=(early[:,:,1]-orig[:,:,1]).max(1)>.5
        for group in [up,~up]:
            v=amp[group&active]
            print('count, outside, median',len(v),sum(v>cap),np.median(v))
    with np.load(root/'e1258'/f'{w}_A.npz') as z:
        ref=z['trace'][115:,:,0]
    for arm in ('full5_M','full5','none','linked_A'):
        if arm=='linked_A':
            a=ref
        else:
            with np.load(root/'e1265'/f'{w}_{arm}.npz') as z:
                a=z['trace'][:,:,0]
        change=abs(np.diff(a))
        print(arm,'below, outside, peak-path, jump-step, jump-path %',
              100*np.array([(a<low).mean(),((a<low)|(a>high)).mean(),(peaks(a)>cap).any(1).mean(),
                            (change>edge).mean(),(change>edge).any(1).mean()]),
              'jump median,p99',np.percentile(change,[50,99]))
        if arm=='full5_M':
            delta=(a-ref).sum(1).mean()/4
            above=(np.maximum(low,a)-np.maximum(low,ref)).sum(1).mean()/4
            print('M minus linked A, total; contribution above floor; below floor',delta,above,delta-above)
