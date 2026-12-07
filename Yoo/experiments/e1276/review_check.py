"""Recompute delivered dose, predictions, overlap and follow-up from archived windows."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score
root=Path('/home/jio/fcsrl_src/results')
split=json.loads((Path(__file__).resolve().parent.parent/'e30/data_manifest.json').read_text())['splits']['train']
for world in ('v11','past148'):
    with np.load(root/'e1276'/f'{world}.npz') as z:
        p,s=z['paths']
        actor,pn,pd,sn,sd=z['scores'].T
        row,t=z['keys'].T
        days=z['days']
    assert len(set(split))==188 and set(days)<=set(split)
    with np.load(root/'e1275'/f'{world}_reachable.npz') as z:
        ref=z['trace']
    df=p[:,:,0]-s[:,:,0]
    dn=p[:,:,1]-s[:,:,1]
    distinct=abs(df[:,0])>1e-6
    changed=(abs(df)>1e-6).any(1)
    pe,se=(p[:,:,1]>4).any(1),(s[:,:,1]>4).any(1)
    prevented=se&~pe
    yok=np.abs(actor-(p[:,0,0]/4500-1))<np.abs(actor-(s[:,0,0]/4500-1))
    lok=(pn<sn)&(pd<=sd)
    print(world,'unchanged first/all',sum(~distinct),sum(~changed),'mean flow and NH4',df.mean(0),dn.mean(0))
    print('positive NH4 at step four',np.mean(dn[:,-1]>0),'near boundary',np.sort(s[prevented,:,1].max(1)))
    for i in np.flatnonzero(prevented):
        follow=ref[row[i],t[i]+4:t[i]+12,1]
        print('followup',days[row[i]//5],row[i]%5,t[i],len(follow),follow[0],follow.max(),yok[i]&lok[i],
              "first S crossing offset",np.flatnonzero(s[i,:,1]>4)[0])
    print('different flow, equal/higher predicted NH4, Lee selected, actor below S',
          sum(distinct),sum(distinct&(pn==sn)),sum(distinct&(pn>sn)),sum(lok&distinct),
          ((actor[distinct]+1)*4500<s[distinct,0,0]).mean())
    cur,prev=ref[row,t-1,1],ref[row,t-2,1]
    print('AUC S risk, current NH4, extrapolation',*[roc_auc_score(se,score) for score in (sn,cur,2*cur-prev)])
    gaps=np.concatenate([np.diff(np.sort(t[row==k])) for k in np.unique(row)])
    print('overlapping prior window / contiguous runs',sum(gaps<4),len(t)-sum(gaps==1))
