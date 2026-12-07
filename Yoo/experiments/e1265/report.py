"""Aggregate committee choices only after computing each trajectory's outcomes."""
import csv
import numpy as np
from members import arms, experiment, out, worlds

pairs=(('blind4','none'),('blind4','linked'),('full5','none'),('full5','linked'),
       ('full5','blind4'),('full5_M','linked'),('full5_M','full5'),('full5_M','linked_M'))

def daily(trace):
    return np.stack((trace[:,:,0].sum(1)/4,15*(trace[:,:,1]>4).sum(1),15*(trace[:,:,2]>2).sum(1)),
                    axis=1).reshape(90,5,3).mean(1)

def write(name,rows):
    with (out/name).open('x') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)

def compare(a,b):
    return np.stack((100*(a[...,0]/b[...,0]-1),a[...,1]-b[...,1],a[...,2]-b[...,2]),axis=-1)

def main():
    with np.load(experiment.root/'e1260/locked.npz') as z:
        mask=z['blocks']>0
        days=z['days'][mask]
        groups=[np.flatnonzero(z['blocks'][mask]==j) for j in range(1,5)]
    rng=np.random.default_rng(0)
    ix=np.concatenate([rng.choice(g,(3000,len(g))) for g in groups],axis=1)
    ops,cs,history=[],[],[]
    for w in worlds:
        with np.load(experiment.root/'e1258'/f'{w}_A.npz') as z:
            np.testing.assert_array_equal(z['day'][mask],days)
            res={'linked':daily(z['trace'][np.repeat(mask,5)])}
        with np.load(experiment.root/'e1264'/f'{w}_M.npz') as z:
            np.testing.assert_array_equal(z['day'],days)
            res['linked_M']=daily(z['trace'])
        for arm in arms:
            with np.load(out/f'{w}_{arm}.npz') as z:
                np.testing.assert_array_equal(days,z['day'])
                res[arm]=daily(z['trace'])
        res['blind4']=np.stack([res[f'omit{j}'] for j in range(5)]).mean(0)
        metrics=('air_m3','nh4_min','do_min')
        for arm,values in res.items():
            ops.append(dict(world=w,arm=arm,**dict(zip(metrics,values.mean(0)))))
            for d,x in zip(days,values):
                history.append(dict(world=w,arm=arm,day=d,**dict(zip(metrics,x))))
        for arm,ref in pairs:
            a,b=res[arm],res[ref]
            effect=compare(a.mean(0),b.mean(0))
            low,high=np.quantile(compare(a[ix].mean(1),b[ix].mean(1)),[.025,.975],axis=0)
            for k,key in enumerate(('air_pct','nh4_min','do_min')):
                cs.append(dict(world=w,arm=arm,ref=ref,metric=key,delta=effect[k],low=low[k],high=high[k]))
    write('daily.csv',history)
    write('operations.csv',ops)
    write('contrasts.csv',cs)

if __name__=='__main__':
    main()
