import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from forward import base, RAW, EVAL, HERE, PREDICTORS

TABLES=Path(os.getenv('E1150_TABLES',HERE))
NAMES=['last','forest','recorded','N','F','H']
PAIRS=[('forest','last'),('forest','N'),('F','H'),('F','N'),('recorded','forest')]


def data():
    with np.load(RAW/'inputs.npz') as src:
        days=src['day']
        extra=np.concatenate([src['states'][:,:,0].T[None],src['priorities']])
    groups=[]
    for fits,modes in ((base.OLD,PREDICTORS),(EVAL,['target'])):
        rows=[]
        for fit in fits:
            with np.load(RAW/f'fit_{fit}.npz') as z:
                np.testing.assert_array_equal(z['day'],days)
                np.testing.assert_array_equal(z['modes'],modes)
                rows.append(z['values'].mean(-1))
        groups.append(np.mean(rows,axis=0).transpose(1,0,2))
    return days,np.concatenate([groups[0],extra,groups[1]])


def resampled(days,values,rng):
    offset=(days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
    length=int(offset[-1]+1)
    starts=rng.integers(length,size=(399,(length+3)//4,1))
    calendar=((starts+np.arange(4))%length).reshape(399,-1)[:,:length]
    draws=[np.arange(len(days))]
    for draw in calendar:
        counts=np.bincount(draw,minlength=length)[offset]
        draws.append(np.repeat(np.arange(len(days)),counts))
    results=[]
    for ix in draws:
        ranks=rankdata(values[:,:,ix],axis=-1)
        ranks-=ranks.mean(-1,keepdims=True)
        ranks/=np.linalg.norm(ranks,axis=-1,keepdims=True)
        results.append((ranks[:-1]*ranks[-1]).sum(-1).mean(-1))
    results=np.array(results).T
    assert np.isfinite(results).all()
    return results


def assess():
    days,panel=data()
    rng=np.random.default_rng(1121)
    periods=[resampled(days[ix],panel[:,:,ix],rng) for ix in np.array_split(np.arange(54),2)]
    rows=[]
    limits={}
    for name,vals in zip(('equal_periods','first27','later27'),[np.mean(periods,axis=0),*periods]):
        differences=[vals[NAMES.index(a)]-vals[NAMES.index(b)] for a,b in PAIRS]
        for key,v in zip(NAMES+[a+'-'+b for a,b in PAIRS],[*vals,*differences]):
            lo,hi=np.quantile(v[1:],[.025,.975])
            rows.append([name,key,v[0],lo,hi])
            if name=='equal_periods':
                limits[key]=(v[0],lo)
    gates={'forest_absolute':bool(limits['forest'][0]>=.39)}
    for a,b in PAIRS[:4]:
        k=a+'-'+b
        gates[k]=bool(limits[k][1]>0)
    gates['forest_gate']=all(gates[k] for k in ('forest_absolute','forest-last','forest-N'))
    gates['representation_gate']=gates['F-H'] and gates['F-N']
    TABLES.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=['period','condition','point','lo','hi']).to_csv(TABLES/'ranks.csv',index=False)
    (TABLES/'verdict.json').write_text(json.dumps(gates,indent=2)+'\n')
    print(gates,flush=True)


if __name__=='__main__':
    assess()
