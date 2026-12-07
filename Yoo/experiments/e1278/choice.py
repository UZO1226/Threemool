"""Fit window-level rules on earlier dates and apply them to three-hour paired rollouts."""
from itertools import product
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1278_OUT',root/'e1278'))
worlds = ('v11','past148')
names = ['NH4','max_DO','air','delta_NH4','delta_air','Yoo','Lee_P_NH4','Lee_P_DO','Lee_S_NH4','Lee_S_DO']


def load(world):
    with np.load(root/'e1277'/f'{world}.npz') as data:
        keys,paths,days = data['keys'],data['paths'],data['days']
    with np.load(root/'e1275'/f'{world}_reachable.npz') as data:
        history = data['trace']
        np.testing.assert_array_equal(days,data['day'])
    with np.load(root/'e1276'/f'{world}.npz') as data:
        keep = data['keys'][:,1]<=83
        np.testing.assert_array_equal(keys,data['keys'][keep])
        scores = data['scores'][keep]
    row,t = keys.T
    prev,older = history[row,t-1],history[row,t-2]
    x = np.column_stack((prev[:,1],prev[:,2],prev[:,0],prev[:,1]-older[:,1],
                         prev[:,0]-older[:,0],scores))
    y = np.stack((paths[:,:,:,0].sum(2)/4,15*(paths[:,:,:,1]>4).sum(2),
                  15*(paths[:,:,:,2]>2).sum(2)),axis=-1).transpose(1,0,2)
    assert x.shape==(len(keys),len(names)) and np.isfinite(x).all() and np.isfinite(y).all()
    assert (days[1:]>days[:-1]).all() and len(days)==90
    return keys,days,x,y


def choose(x,rule):
    j,cut,left,right = rule
    if j<0:
        return np.full(len(x),left,int)
    return np.where(x[:,j]<=cut,left,right)


def candidates(x,features):
    for a in range(3):
        yield (-1,0.,a,a)
    for j in range(features):
        for cut in np.unique(np.quantile(x[:,j],[.25,.5,.75])):
            low = x[:,j]<=cut
            if low.all() or not low.any():
                continue
            for left,right in product(range(3),repeat=2):
                if left!=right:
                    yield (j,float(cut),left,right)


def fit(x,y,features):
    ref = y[:,0].sum(0)
    best = float('inf')
    for rule in candidates(x,features):
        totals = y[np.arange(len(y)),choose(x,rule)].sum(0)
        if (totals[1:]<=ref[1:]).all() and totals[0]<best:
            winner,best = rule,totals[0]
    return winner


def oracles(y):
    ok = (y[:,:,1:]<=y[:,0:1,1:]).all(2)
    return np.where(ok,y[:,:,0],np.inf).argmin(1),y[:,:,0].argmin(1)


def smoke():
    x=np.arange(4).reshape(-1,1)
    y=np.zeros((4,3,3))
    y[:,:,0]=[[5,2,1],[5,2,1],[5,8,1],[5,8,1]]
    y[:,2,1]=1
    assert fit(x,y,0)==(-1,0.,0,0)
    np.testing.assert_array_equal(choose(x,fit(x,y,1)),[1,1,0,0])
    safe,free=oracles(y)
    np.testing.assert_array_equal(safe,[1,1,0,0])
    np.testing.assert_array_equal(free,[2]*4)
    print('synthetic feasibility, tie order and both hindsight choices verified')


def main():
    out.mkdir(exist_ok=False)
    data={w:load(w) for w in worlds}
    rules={}
    for w,(keys,days,x,y) in data.items():
        train=keys[:,0]//5<45
        for policy,n in [('constant',0),('sensors',5),('combined',10)]:
            rules[w,policy]=fit(x[train],y[train],n)
    records=[dict(source=w,policy=p,feature='constant' if j<0 else names[j],j=j,
                  threshold=cut,left=left,right=right) for (w,p),(j,cut,left,right) in rules.items()]
    pd.DataFrame(records).to_csv(out/'rules.csv',index=False)
    with np.load(root/'e1260/locked.npz') as z:
        blocks=z['blocks'][23:][45:]
        evaluation=z['days'][23:][45:]
    groups=[np.flatnonzero(blocks==b) for b in np.unique(blocks)]
    rng=np.random.default_rng(0)
    draws=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
    points,daily,raw=[],[],[]
    gates={}
    for w,(keys,days,x,y) in data.items():
        np.testing.assert_array_equal(days[45:],evaluation)
        test=keys[:,0]//5>=45
        keys,x,y=keys[test],x[test],y[test]
        date=keys[:,0]//5-45
        row=np.arange(len(y))
        ref=y[:,0]
        safe,free=oracles(y)
        selections={('future','window_safe'):safe,('future','min_air'):free}
        selections.update({k:choose(x,v) for k,v in rules.items()})
        selections.update({('fixed',arm):np.full(len(y),i) for i,arm in enumerate('PSR')})
        for (src,p),a in selections.items():
            chosen=y[row,a]
            diff=chosen-ref
            daily_sum=np.stack([np.bincount(date,weights=v,minlength=45) for v in
                                [*diff.T,ref[:,0],np.ones(len(row))]],axis=1)
            def stats(sums):
                return np.stack([100*sums[...,0]/sums[...,3],sums[...,1]/sums[...,4],
                                 sums[...,2]/sums[...,4]],axis=-1)
            vals=stats(daily_sum.sum(0))
            ci=np.quantile(stats(daily_sum[draws].sum(1)),[.025,.975],axis=0)
            meta=dict(target=w,source=src,policy=p)
            counts=np.bincount(a,minlength=3)
            record=dict(**meta,n=len(row),P=counts[0],S=counts[1],R=counts[2])
            for i,name in enumerate(['air_pct','nh_minutes','do_minutes']):
                record.update({name:vals[i],name+'_low':ci[0,i],name+'_high':ci[1,i]})
            points.append(record)
            for d,nums in zip(evaluation,daily_sum):
                daily.append(dict(**meta,date=d,**dict(zip(['air_diff','nh_diff','do_diff','ref_air','n'],nums))))
            raw.append(pd.DataFrame(dict(**meta,date=evaluation[date],path=keys[:,0],t=keys[:,1],arm=a)))
        src=next(v for v in worlds if v!=w)
        c=y[row,selections[src,'combined']].sum(0)
        base=ref.sum(0)
        others=[y[row,selections[src,k]].sum(0) for k in ('sensors','constant')]
        gates[w]=dict(joint=bool(c[0]<=.99*base[0] and (c[1:]<=base[1:]).all()),
                      added=all(bool(c[0]<v[0] and (c[1:]<=v[1:]).all()) for v in others))
    pd.concat(raw).to_csv(out/'choices.csv',index=False)
    pd.DataFrame(points).to_csv(out/'effects.csv',index=False)
    pd.DataFrame(daily).to_csv(out/'daily.csv',index=False)
    (out/'gates.json').write_text(json.dumps(gates,indent=2)+'\n')
    print(gates)


if __name__=='__main__':
    smoke() if sys.argv[1:]==['smoke'] else main()
