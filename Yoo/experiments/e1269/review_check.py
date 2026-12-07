from pathlib import Path
import numpy as np
root=Path('/home/jio/fcsrl_src/results')
for world in ['v11','past148']:
    with np.load(root/'e1268'/f'{world}.npz') as z:
        ref=z['trace'][0]; advance=z['trace'][4]; events=z['event']; days=z['day']; init=z['initial']
    nh=np.c_[init,ref[:,:,1]]
    seen=nh.astype(np.float32).astype(float)
    times=np.arange(12,88)
    alert=(seen[:,times]<=4)&(seen[:,times]+4*(seen[:,times]-seen[:,times-1])>4)
    new=(nh[:,:-1]<=4)&(nh[:,1:]>4)
    future=np.logical_or.reduce([new[:,times+k] for k in range(4)])
    normal=seen[:,times]<=4
    ep=np.flatnonzero(events>=0); end=events[ep]
    print(world,'all triggers, hits, normal origins, hits:',alert.sum(),future[alert].sum(),normal.sum(),future[normal].sum())
    def rule(ids,t):
        return (seen[ids,t]<=4)&(seen[ids,t]+4*(seen[ids,t]-seen[ids,t-1])>4)
    print('exact, any six preceding incl endpoint observation, last',rule(ep,end-3).sum(),np.logical_or.reduce([rule(ep,end-i) for i in range(7)]).sum(),rule(ep,end).sum())
    print('extrapolated, actual rise',np.median(seen[ep,end-3]+4*(seen[ep,end-3]-seen[ep,end-4])),np.median(nh[ep,end+1]-nh[ep,end-3]))
    for arm in ['trend','shift','oracle']:
        with np.load(root/'e1269'/f'{world}_{arm}.npz') as z:
            start=z['start']; trace=z['trace']
        rows=np.flatnonzero(start>=0)
        t=np.arange(95)-start[rows,None]
        delta=trace[rows]-ref[rows]
        vol=delta[:,:,0]/4
        during=(t>=0)&(t<4)
        after=(t>=4)&(t<20)
        n=((trace[rows,:,1]>4).astype(int)-(ref[rows,:,1]>4))*15
        d=((trace[rows,:,2]>2).astype(int)-(ref[rows,:,2]>2))*15
        print(arm,'n,air during, after (available), after complete counts, daily, NH during, NH later, DO during',len(rows),vol[during].sum()/len(rows),vol[after].sum()/len(rows),sum(start[rows]<=75),vol.sum()/len(rows),n[during].sum()/len(rows),n[t>=4].sum()/len(rows),d[during].sum()/len(rows))
        if arm=='trend':
            print('event after, within, before, never',sum((start[ep]>=0)&(end>=start[ep]+4)),sum((start[ep]>=0)&(end>=start[ep])&(end<start[ep]+4)),sum((start[ep]>=0)&(end<start[ep])),sum(start[ep]<0))
        daydiff=((trace[:,:,1]>4).sum(1)-(ref[:,:,1]>4).sum(1)).reshape(-1,5).mean(1)*15
        print('day sum, Jun18, Jul15, Jul16, up/down',daydiff.sum(),*[daydiff[days==k].item() for k in ['2021-06-18','2021-07-15','2021-07-16']],sum(daydiff>0),sum(daydiff<0))
    print('advance June18',15*((advance[:,:,1]>4).sum(1)-(ref[:,:,1]>4).sum(1)).reshape(-1,5).mean(1)[days=='2021-06-18'])
