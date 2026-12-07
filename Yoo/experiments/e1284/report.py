"""Evaluate recorded-command reduction and equal-volume allocation contrasts."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

out=Path(os.environ.get('E1284_OUT','/home/jio/fcsrl_src/results/e1284'))


def metric(v,r):
    x,y=v.mean(axis=-2),r.mean(axis=-2)
    diff=x-y
    diff[...,0]=100*(x[...,0]/y[...,0]-1)
    return diff


def main():
    rows,days_out,gates=[],[],[]
    for w in ('v11','past148'):
        with np.load(out/f'{w}.npz') as z:
            x=z['states']
            values=np.stack((z['flow'].sum(-1).mean(-1)/4,
                (x[...,0]>4).sum(-1).mean(-1)*15,
                (x[...,2:].max(-1)>2).sum(-1).mean(-1)*15),axis=-1)
            days,b,alphas,arms=[z[k] for k in ('days','blocks','scales','arms')]
        rng=np.random.default_rng(0)
        draws=np.column_stack([rng.choice(g,(3000,len(g))) for k in np.unique(b)
                               for g in [np.flatnonzero(b==k)]])
        for i,a in enumerate(alphas):
            for arm,v in zip(arms,values[i]):
                for day,(air,nh,do) in zip(days,v):
                    days_out.append(dict(world=w,alpha=a,arm=arm,day=day,air=air,nh=nh,do=do))
            guard=values[i,1]
            gate=dict(world=w,alpha=a)
            for j in (0,2):
                ref=values[i,j]
                est=metric(guard,ref)
                lo,hi=np.quantile(metric(guard[draws],ref[draws]),[.025,.975],axis=0)
                row=dict(world=w,alpha=a,reference=arms[j])
                for k,name in enumerate(['air_pct','nh_min','do_min']):
                    row[name],row[name+'_low'],row[name+'_high']=est[k],lo[k],hi[k]
                rows.append(row)
                if j==0:
                    gate['joint']=bool(est[0]<=-1 and np.max(est[1:])<=0)
                else:
                    gate['timing']=bool(hi[1]<0 and est[2]<=0)
            gates.append(gate)
    for name,collection in [('effects',rows),('daily',days_out),('gates',gates)]:
        pd.DataFrame(collection).to_csv(out/(name+'.csv'),index=False,mode='x')


if __name__=='__main__':
    main()
