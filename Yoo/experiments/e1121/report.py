"""Paired calendar-block estimates for first budget crossings."""
import json
from pathlib import Path
import os

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('E1121_OUT','/home/jio/fcsrl_src/results/e1121'))
FITS=(0,198,1,2,3,4,5,6)
METRICS=('air_pct','nh','nh_minutes','do_minutes')
BUDGETS=(1.,1.5,2.)
LIMIT=np.array([.05,1860/432,720/432])


def weights(dates):
    offsets=(dates.astype('datetime64[D]')-np.datetime64(dates[0])).astype(int)
    length=offsets[-1]+1
    rng=np.random.default_rng(1121)
    starts=rng.integers(length,size=(399,(length+3)//4,1))
    blocks=((starts+np.arange(4))%length).reshape(399,-1)[:,:length]
    counts=np.stack([np.bincount(b,minlength=length)[offsets] for b in blocks])
    assert (counts.sum(1)>0).all()
    return np.vstack([np.ones(len(dates))/len(dates),counts/counts.sum(1,keepdims=True)])


def crossing(curve,budget):
    result=np.full((len(curve),4),np.nan)
    points=np.concatenate([np.zeros((len(curve),1,4)),curve],axis=1)
    for row,line in enumerate(points):
        crossings=np.flatnonzero(line[:,0]>=budget)
        if crossings.size:
            hi=crossings[0]
            low,high=line[hi-1],line[hi]
            mix=(budget-low[0])/(high[0]-low[0])
            result[row]=low+mix*(high-low)
            np.testing.assert_allclose(result[row,0],budget)
    return result


def summary(v):
    boot=v[1:][np.isfinite(v[1:])]
    return (v[0],*(np.quantile(boot,[.025,.975]) if len(boot) else (np.nan,np.nan)),len(boot))


def main():
    data=[];matches=[];contrasts=[];individual=[];decisions={}
    for period in ('held','dev_raw'):
        runs=[];cmd=[]
        for fit in FITS:
            with np.load(OUT/f'{period}_{fit}.npz') as z:
                dates=z['day']
                arms=z['arm'];qs=z['q'];flags=z['last']
                v=z['metrics'].reshape(-1,27,5,4).mean(2)
                act=z['actions'].sum(-1).reshape(-1,27,5).mean(2)
                assert np.isfinite(v).all()
            diff=v.mean(1)-v[0].mean(0)
            diff[:,0]*=-100/v[0,:,0].mean()
            for i in range(len(arms)):individual.append([period,fit,arms[i],qs[i],flags[i],*diff[i]])
            runs.append(v);cmd.append(act)
        w=weights(dates)
        daily=np.mean(runs[1:],axis=0)
        raw=np.einsum('bd,rdk->brk',w,daily)
        delta=raw-raw[:,:1]
        delta[:,:,0]*=-100/raw[:,0,0,None]
        counts=np.mean(cmd[1:],axis=(0,2))
        for i in range(len(arms)):
            for m,metric in enumerate(METRICS):
                data.append([period,flags[i],arms[i],qs[i],metric,*summary(delta[:,i,m]),counts[i]])
        for last in (False,True):
            count=0;rule=False
            for budget in BUDGETS:
                lines={}
                passes={}
                for arm in ('N','M','F','H'):
                    ids=np.flatnonzero((flags==last)&(arms==arm))
                    assert np.array_equal(qs[ids],[20,25,35,50,60])
                    vals=crossing(delta[:,ids],budget)
                    lines[arm]=vals
                    passes[arm]=bool(np.all(vals[0,1:]<=LIMIT) and np.isfinite(vals[0,0]))
                    for m,metric in enumerate(METRICS):
                        matches.append([period,last,budget,arm,metric,*summary(vals[:,m]),passes[arm]])
                gains=[]
                for ref,arm in [('M','F'),('H','F'),('N','M'),('N','F')]:
                    g=summary(lines[ref][:,1]-lines[arm][:,1])
                    contrasts.append([period,last,budget,ref,arm,*g])
                    if arm=='F' and ref in ('M','H'):
                        gains.append(g[1]>0 and g[3]==399 and np.isfinite(g[0]))
                count+=int(all(gains) and passes['F'])
                if budget>=1.5 and np.isfinite(lines['N'][0,0]):
                    rule|=passes['M'] and not passes['N']
            decisions[f'{period}_last_{int(last)}']=dict(F_cells=count,F_candidate=count>=2,M_candidate=bool(rule))
    stats=['point','lo','hi','valid']
    for name,rows,cols in [
        ('curves',data,['period','last','arm','q','metric',*stats,'cuts_per_day']),
        ('matched',matches,['period','last','budget','arm','metric',*stats,'pass']),
        ('contrasts',contrasts,['period','last','budget','ref','arm',*stats]),
        ('fits',individual,['period','fit','arm','q','last',*METRICS])]:
        pd.DataFrame(rows,columns=cols).to_csv(HERE/f'{name}.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(decisions,indent=2)+'\n')
    print(json.dumps(decisions,indent=2))


if __name__=='__main__':main()
