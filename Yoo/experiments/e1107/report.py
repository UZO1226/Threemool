"""Partial rank associations with paired training seeds and date blocks."""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fit import CONDITIONS, MODES, OUT
from data import HERE

TARGETS=('daily','local')


def associations(scores, truth, nh, ix):
    # observations x stage x seed x mode, re-rank after each date resample
    result=[]
    for stage in range(1,7):
        pred=scores[ix,stage].reshape(len(ix),-1)
        values=np.column_stack((pred,truth[ix,stage],nh[ix,stage]))
        ranked=rankdata(values,axis=0)
        ranked-=ranked.mean(axis=0)
        control=ranked[:,-1:]
        r=ranked[:,:-1]
        r=r-control*((control*r).sum(0)/(control**2).sum())
        norm=np.linalg.norm(r,axis=0)
        if np.any(norm<1e-10):
            raise ValueError('Undefined partial correlation in date sample')
        r/=norm
        result.append((r[:,:-2].T@r[:,-2:]).reshape(16,len(MODES),2))
    return np.mean(result,axis=0)


def contrasts(a):
    return np.stack((a[...,4,:]-a[...,3,:],a[...,2,:]-a[...,1,:],
                     a[...,4,:]-a[...,2,:],(a[...,4,:]-a[...,3,:])-(a[...,2,:]-a[...,1,:])),axis=-2)


def main():
    seeds,summary,pairs=[],[],[]
    rng=np.random.default_rng(1107)
    si=rng.integers(16,size=(10000,16))
    di=((rng.integers(27,size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    contrasts_names=('prefix_full_minus_head','terminal_full_minus_head','full_prefix_minus_terminal','interaction')
    for c in CONDITIONS:
        with np.load(OUT/f'{c}.npz') as z:
            truth=np.stack([z[k] for k in TARGETS],axis=-1);nh=z['state'][...,0]
        vals=[]
        for s in range(16):
            with np.load(OUT/f'seed{s}/scores.npz') as z:
                np.testing.assert_array_equal(z['modes'],MODES)
                vals.append(z[c][...,0]-z[c][...,1])
        x=np.array(vals).transpose(2,3,0,1)
        a=associations(x,truth,nh,np.arange(135))
        date_est=np.stack([associations(x,truth,nh,(5*ids[:,None]+np.arange(5)).ravel()).mean(0) for ids in di])
        for m,name in enumerate(MODES):
            for t,target in enumerate(TARGETS):
                v=a[:,m,t]
                row=dict(condition=c,arm=name,target=target,mean=v.mean(),positive=int((v>0).sum()))
                row['seed_lo'],row['seed_hi']=np.quantile(v[si].mean(1),[.025,.975])
                row['day_lo'],row['day_hi']=np.quantile(date_est[:,m,t],[.025,.975])
                summary.append(row)
                seeds.extend(dict(condition=c,arm=name,target=target,seed=s,partial=w) for s,w in enumerate(v))
        d=contrasts(a);bd=contrasts(date_est)
        for j,name in enumerate(contrasts_names):
            for t,target in enumerate(TARGETS):
                v=d[:,j,t]
                row=dict(condition=c,target=target,contrast=name,mean=v.mean())
                row['seed_lo'],row['seed_hi']=np.quantile(v[si].mean(1),[.025,.975])
                row['day_lo'],row['day_hi']=np.quantile(bd[:,j,t],[.025,.975])
                pairs.append(row)
    summary=pd.DataFrame(summary);pairs=pd.DataFrame(pairs)
    primary=summary.query("arm=='prefix_full'");unique=pairs.query("contrast=='prefix_full_minus_head'")
    signal=(primary['mean']>=.1)&(primary.positive>=12)
    verdict=dict(signal_cells=int(signal.sum()),signal=bool(signal.all()),
                 unique_positive_cells=int((unique.seed_lo>0).sum()),
                 representation=bool(signal.all() and (unique.seed_lo>0).all()))
    for filename,table in [('summary',summary),('paired',pairs),('seeds',pd.DataFrame(seeds))]:
        table.to_csv(HERE/f'{filename}.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(primary.to_string(index=False),unique.to_string(index=False),verdict,sep='\n',flush=True)


if __name__=='__main__':
    main()
