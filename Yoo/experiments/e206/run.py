"""Sensitivity of paired operating outcomes to days with clipped NH4 states."""
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

METRICS=['air','nh','do']
PAIRS=[('selected','native'),('shield','native'),('selected','shield')]


def model_cap(root, model, prefix):
    folder=(root/f'e139/main/prefix{prefix}/prepared' if model=='raw'
            else root/f'e198/prefix{prefix}')
    with (folder/'surrogate.pkl').open('rb') as f:
        return float(pickle.load(f)['hi'][0])


def read_run(path, cap, detailed):
    with np.load(path) as z:
        nh=z['nh4']
        ids=pd.DataFrame(dict(day=z['day'],member=z['member']))
        assert nh.shape==(200,95) and np.isfinite(nh).all() and nh.max()<=cap+1e-8
        assert len(ids.drop_duplicates())==200 and ids.groupby('day').size().eq(5).all()
        ids['hits']=np.isclose(nh,cap,rtol=0,atol=1e-8).sum(axis=1)
        if detailed:
            ids['air']=z['air'].sum(1,dtype=float)/4
            ids['nh']=(nh>4).sum(1)*15
            ids['do']=(z['max_do']>2).sum(1)*15
    return ids


def pass_rule(delta,ref):
    quality=delta[1:]<=1e-8 if ref=='shield' else delta[1:] < -1e-8
    return bool(delta[0]<-1e-6 and quality.all())


def interval(values,mask,index):
    counts=mask[index].sum(axis=1)
    valid=counts>0
    if not valid.any():
        return np.full((2,3),np.nan),0
    boot=(values*mask[:,None])[index].sum(axis=1)[valid]/counts[valid,None]
    return np.quantile(boot,[.025,.975],axis=0),int(valid.sum())


def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    cells=[]
    inventory=[]
    cap={(w,p):model_cap(root,w,p) for w in ('raw','refit') for p in (108,148)}
    for exp in ('e199','e201','e202'):
        for w in ('raw','refit'):
            for path in sorted((root/exp/w).glob('*/*.npz')):
                parent=path.parent.name
                seed=int(parent.split('s')[-1])
                p=108 if exp=='e202' else int(parent.split('_')[0][1:])
                df=read_run(path,cap[w,p],exp=='e202')
                count=df.groupby('day').hits.sum()
                inventory.append(dict(exp=exp,model=w,prefix=p,seed=seed,arm=path.stem,
                                      cap=cap[w,p],hits=count.sum(),steps=19000,hit_days=(count>0).sum()))
                if exp=='e202':
                    daily=df.groupby('day')[METRICS].mean().assign(hits=count)
                    cells.append(daily.reset_index().assign(arm=path.stem,seed=seed,model=w))
    inv=pd.DataFrame(inventory)
    assert inv.groupby('exp').size().to_dict()=={'e199':300,'e201':200,'e202':30}
    inv.to_csv(out/'inventory.csv',index=False)
    daily=pd.concat(cells,ignore_index=True)
    dates=sorted(daily.day.unique())
    assert len(dates)==40 and len(daily)==1200
    full=daily.groupby('day').hits.sum().loc[dates].to_numpy()>0
    pd.DataFrame(dict(day=dates,hit=full)).to_csv(out/'dates.csv',index=False)
    means=[]; effects=[]; decisions=[]; intervals=[]
    index=(np.random.default_rng(0).integers(40,size=(10000,8,1))+np.arange(5)).reshape(-1,40)%40
    for cand,ref in PAIRS:
        group_diffs={}
        for (seed,w),cell in daily.groupby(['seed','model']):
            local=cell.groupby('day').hits.sum().loc[dates].to_numpy()>0
            deltas=(cell[cell.arm==cand].set_index('day')[METRICS]
                    -cell[cell.arm==ref].set_index('day')[METRICS]).loc[dates].to_numpy()
            assert np.isfinite(deltas).all()
            group_diffs[seed,w]=deltas
            for name,mask in [('all',np.ones(40,bool)),('clean',~full),('hit',full),
                              ('local_clean',~local),('local_hit',local)]:
                v=deltas[mask].mean(axis=0) if mask.any() else np.full(3,np.nan)
                effects.append(dict(candidate=cand,reference=ref,seed=seed,model=w,group=name,
                                    days=mask.sum(),**dict(zip(METRICS,v)),win=pass_rule(v,ref) if mask.any() else None))
            for mask in (local,full):
                np.testing.assert_allclose(deltas.sum(0),deltas[mask].sum(0)+deltas[~mask].sum(0))
        for w in ('raw','refit'):
            d=np.stack([group_diffs[s,w] for s in range(10,15)]).mean(0)
            for group,mask in [('all',np.ones(40,bool)),('clean',~full),('hit',full)]:
                ci,n=interval(d,mask,index)
                for i,k in enumerate(METRICS):
                    intervals.append(dict(candidate=cand,reference=ref,model=w,group=group,
                                          metric=k,days=mask.sum(),delta=d[mask,i].mean() if mask.any() else np.nan,
                                          lower=ci[0,i],upper=ci[1,i],valid=n))
    e=pd.DataFrame(effects)
    for (cand,ref,group),sub in e.groupby(['candidate','reference','group']):
        elig=sub.days.gt(0).groupby(sub.seed).all()
        wins=sub.win.eq(True).groupby(sub.seed).all()
        decisions.append(dict(candidate=cand,reference=ref,group=group,eligible=elig.sum(),wins=wins.sum()))
    for exp,filename,pcol,prefix in [('e139','day','prefix',148),('e140','date','offset',148)]:
        table=pd.read_csv(Path(__file__).resolve().parents[1]/exp/'replay.csv')
        table=table[table[pcol]==prefix]
        if exp=='e140':table=table[table.prefix==108]
        t=table.set_index(filename).loc[dates]
        for name,mask in [('all',np.ones(40,bool)),('clean',~full),('hit',full)]:
            sub=t.loc[mask]
            means.append(dict(replay=exp,group=name,days=len(sub),observed=sub.observed_nh4_min.mean(),
                              predicted=sub.replay_nh4_min.mean(),mae=abs(sub.replay_nh4_min-sub.observed_nh4_min).mean()))
    e.to_csv(out/'contrasts.csv',index=False)
    pd.DataFrame(intervals).to_csv(out/'intervals.csv',index=False)
    pd.DataFrame(means).to_csv(out/'replay.csv',index=False)
    dec=pd.DataFrame(decisions)
    dec.to_csv(out/'decisions.csv',index=False)
    print('530 runs,',int(inv.steps.sum()),'transitions;',len(dates)-full.sum(),'common cap-free days;',full.sum(),'hit days')
    print(dec[dec.group.isin(['all','clean','hit'])].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.root,a.out)
