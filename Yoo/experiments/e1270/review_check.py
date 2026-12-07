from pathlib import Path
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
for w in ('v11','past148'):
    with np.load(root/'e1270'/f'{w}.npz') as z:
        traces,ev,starts,leads,days=[z[k] for k in ('trace','event','start','lead','day')]
    with np.load(root/'e1269'/f'{w}_reference.npz') as z:
        ref=z['trace']
    ids=np.flatnonzero(ev>=0)
    end=ev[ids]
    a=ref[ids,end,0]; b=ref[ids,end+1,0]
    print(w,'eligible,total',len(ids),len(ev),'max at e,e+1',(a==9000).sum(),(b==9000).sum())
    print('factual violations on selected paths and all paths',(ref[ids,:,1]>4).sum(),(ref[:,:,1]>4).sum())
    for arm,lead in enumerate(leads):
        tr=traces[arm]
        s=starts[arm,ids]
        times=s[:,None]+np.arange(4)
        extra=(tr[ids[:,None],times,0]-ref[ids[:,None],times,0])/4
        mask=times<=end[:,None]
        returns=[np.flatnonzero(tr[i,e:,1]>4) for i,e in zip(ids,end)]
        observed=[arr[0] for arr in returns if len(arr)]
        n=np.logical_or.reduce(tr[ids,:,0]!=ref[ids,:,0],axis=1).sum()
        print(lead,'pulse/pre m3',extra.sum(1).mean(),(extra*mask).sum(1).mean(),'changed',n,
              'prevented,clear,delay incl immediate',(tr[ids,end,1]<=4).sum(),len(ids)-len(observed),np.median(observed))
    diff=((traces[-1,:,:,1]>4).sum(axis=1)-(traces[0,:,:,1]>4).sum(axis=1)).reshape(90,5).mean(1)*15
    print('60-0 day sum,worst saved date, excluding,date signs',diff.sum(),days[diff.argmin()],diff.sum()-diff.min(),sum(diff<0),sum(diff>0))
