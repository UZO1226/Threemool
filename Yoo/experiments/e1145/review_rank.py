"""Paired date-block rank alignment for isolated 3-hour reductions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OLD = (0,198,1,2,3,4,5,6)


def targets():
    values = []
    for seed in range(113101,113109):
        with np.load(ROOT/f'e1143/fit_{seed}.npz') as z:
            codes = z['schedules'][1 << np.arange(6)]
            np.testing.assert_array_equal(codes,np.eye(6))
            data = z['metrics']
            values.append((data[1 << np.arange(6),:,1]-data[0,:,1]).reshape(6,81,5).mean(-1))
    return np.mean(values,axis=0)


def bootstrap(scores, target, days):
    offsets=(days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
    np.testing.assert_array_equal(offsets,np.arange(81))
    starts=np.random.default_rng(1121).integers(81,size=(399,21,1))
    draws=((starts+np.arange(4))%81).reshape(399,-1)[:,:81]
    draws=np.vstack([offsets,draws])
    both=np.concatenate((scores,target[None]))
    ranks=rankdata(both[:,:,draws],axis=-1)
    ranks-=ranks.mean(-1,keepdims=True)
    ranks/=np.linalg.norm(ranks,axis=-1,keepdims=True)
    rho=(ranks[:-1]*ranks[-1]).sum(-1)
    assert np.isfinite(rho).all()
    return rho.mean(1),rho[:,:,0]


def interval(values):
    return [values[0],*np.quantile(values[1:],[.025,.975])]


def audit():
    with np.load(ROOT/'e1112/train.npz') as z:
        days=z['day']
        nh=z['state'][:,1:,0].reshape(81,4,6).mean(1).T
    panels=[]
    for fit in OLD:
        modes=[]
        for exp in ('e1135','e1136'):
            with np.load(ROOT/f'{exp}/train_{fit}.npz') as z:
                np.testing.assert_array_equal(z['day'],days)
                modes.append(z['scores'])
        panels.append(np.concatenate(modes,axis=1).reshape(6,6,81,4).mean(-1))
    names=['full','share','persist','clock','z_persist','z_clock','N']
    scores=np.concatenate((np.mean(panels,axis=0).transpose(1,0,2),nh[None]))
    rho,_=bootstrap(scores,targets(),days)
    rows=[[n,*interval(v)] for n,v in zip(names,rho)]
    for a,b in [('share','persist'),('persist','N'),('clock','N'),('z_persist','persist'),('z_clock','clock')]:
        rows.append([f'{a} minus {b}',*interval(rho[names.index(a)]-rho[names.index(b)])])
    pd.DataFrame(rows,columns=['condition','point','lo','hi']).to_csv(HERE/'review_rank.csv',index=False)

if __name__=='__main__':
    audit()
