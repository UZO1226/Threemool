"""Evaluate daily paired air and two upper-threshold burdens across residual strengths."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

out=Path(os.environ.get('E1283_OUT','/home/jio/fcsrl_src/results/e1283'))


def contrast(candidate,reference):
    c,r=candidate.mean(axis=-2),reference.mean(axis=-2)
    delta=c-r
    delta[...,0]=100*(c[...,0]/r[...,0]-1)
    return delta


def main():
    effects,dates,floors=[],[],[]
    for world in ['v11','past148']:
        with np.load(out/f'{world}.npz') as z:
            s=z['states']
            air=z['flow'].sum(-1).mean(-1)/4
            nh=(s[...,0]>4).sum(-1).mean(-1)*15
            do=(s[...,2:].max(-1)>2).sum(-1).mean(-1)*15
            values=np.stack([air,nh,do],-1)
            days,blocks,scales=z['days'],z['blocks'],z['scales']
            counts=z['floors']
        rng=np.random.default_rng(0)
        draws=np.column_stack([rng.choice(g,(3000,len(g))) for k in np.unique(blocks)
                               for g in [np.flatnonzero(blocks==k)]])
        for i,alpha in enumerate(scales):
            ref,cand=values[i]
            diff=contrast(cand,ref)
            low,high=np.quantile(contrast(cand[draws],ref[draws]),[.025,.975],axis=0)
            leave=np.array([contrast(np.delete(cand,d,0),np.delete(ref,d,0)) for d in range(len(days))])
            row=dict(world=world,alpha=alpha,passed=bool(diff[0]<=-1 and max(diff[1:])<=0))
            for j,name in enumerate(['air_pct','nh_min','do_min']):
                row.update({name:diff[j],name+'_low':low[j],name+'_high':high[j],
                            name+'_loo_min':leave[:,j].min(),name+'_loo_max':leave[:,j].max()})
            effects.append(row)
            for j,(arm,v) in enumerate(zip(['A','cross'],[ref,cand])):
                floors.append(dict(world=world,alpha=alpha,arm=arm,**dict(zip(['nh','no3','do1','do2','do3'],counts[i,j]))))
                for d,(a,n,o) in zip(days,v):
                    dates.append(dict(world=world,alpha=alpha,arm=arm,date=d,air=a,nh_min=n,do_min=o))
    for name,rows in [('effects',effects),('daily',dates),('floor_counts',floors)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,mode='x')
    with (out/'gate.json').open('x') as f:
        json.dump({w:[r['passed'] for r in effects if r['world']==w] for w in ('v11','past148')},f,indent=2)


if __name__=='__main__':
    main()
