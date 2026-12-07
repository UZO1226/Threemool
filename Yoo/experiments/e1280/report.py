"""Evaluate member votes against observed exceedances at aligned target transitions."""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1280_OUT',root/'e1280'))


def events(x):
    return np.stack((x[...,0]>4,x[...,2:].max(-1)>2),axis=-1)


def summarize(paths,state):
    observed=events(state[:,1:])
    probabilities=events(paths).mean(2)
    held=events(state[:,12*(np.arange(95)//12)])
    p=np.concatenate((probabilities,held[None]),axis=0)
    score=((p-observed)**2).mean(2)
    actual=observed.sum(1)*15
    predicted=p.sum(2)*15
    return score,actual,predicted


def main():
    daily=[]
    effects=[]
    gates=[]
    with np.load(root/'e1260/locked.npz') as z:
        dates,blocks=z['days'][23:],z['blocks'][23:]
    for w in ('v11','past148'):
        with np.load(out/f'{w}.npz') as z:
            np.testing.assert_array_equal(z['days'],dates)
            np.testing.assert_array_equal(z['arms'],list('FNOB'))
            b,actual,pred=summarize(z['paths'],z['truth'])
        for half,sl in [('first',slice(0,45)),('second',slice(45,90))]:
            rng=np.random.default_rng(0)
            block=blocks[sl]
            groups=[np.flatnonzero(block==v) for v in np.unique(block)]
            draw=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
            main_gate=True
            attr_gate=True
            for k,sensor in enumerate(['NH4','DO']):
                f,n,o,both,h=b[:,sl,k]
                n_gain=((f-n)+(o-both))/2
                o_gain=((f-o)+(n-both))/2
                np.testing.assert_allclose(n_gain+o_gain,f-both,atol=1e-14)
                for j,arm in enumerate('FNOBH'):
                    for d,date in enumerate(dates[sl]):
                        a=actual[sl,k][d]
                        p=pred[j,sl,k][d]
                        daily.append(dict(world=w,half=half,endpoint=sensor,arm=arm,date=date,
                                          brier=b[j,sl,k][d],observed_min=a,predicted_min=p,absolute_min_error=abs(p-a)))
                comparisons={'B-F':both-f,'B-H':both-h,'N_gain':n_gain,'O_gain':o_gain,
                             'interaction':both-n-o+f,'own_minus_other':(n_gain-o_gain)*(1 if k==0 else -1)}
                for name,v in comparisons.items():
                    low,high=np.quantile(v[draw].mean(1),[.025,.975])
                    effects.append(dict(world=w,half=half,endpoint=sensor,contrast=name,
                                        mean=v.mean(),low=low,high=high))
                    if name in ('B-F','B-H'):
                        main_gate &= high<0
                    if name=='own_minus_other':
                        attr_gate &= low>0
            gates.append(dict(world=w,half=half,beats_both=bool(main_gate),component=bool(attr_gate)))
    df=pd.DataFrame(daily)
    df.to_csv(out/'daily.csv',index=False,mode='x')
    df.groupby(['world','half','endpoint','arm'],sort=False)[['brier','observed_min','predicted_min','absolute_min_error']].mean().to_csv(out/'scores.csv',mode='x')
    pd.DataFrame(effects).to_csv(out/'effects.csv',index=False,mode='x')
    with (out/'gates.json').open('x') as stream:
        json.dump(gates,stream,indent=2)
    print(gates)


if __name__=='__main__':
    main()
