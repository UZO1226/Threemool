"""Score terminal interventions, donor-excluded schedule choices and pilot replays."""
from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd

from replay_day import f, metrics, simulate, library

TOL = np.array([.05+1e-12,0.,0.])


def interval(day_means):
    n=len(day_means)
    starts=np.random.default_rng(228).integers(n,size=(5000,(n+6)//7,1))
    ix=((starts+np.arange(7))%n).reshape(5000,-1)[:,:n]
    return np.quantile(day_means[ix].mean(axis=1),[.025,.975])


def prior(folder,w):
    rows=[]
    with np.load(folder/'history.npz') as z:
        baseline=metrics(z['record'])
        dates,mem,keep=z['day'],z['member'],z['keep']
        for arm in ('e223','e224'):
            h,rest=z[arm],z[arm+'_restore']
            q,qr=metrics(h),metrics(rest)
            vol=100*(1-q[:,0]/baseline[:,0])
            volr=100*(1-qr[:,0]/baseline[:,0])
            s=z[arm+'_scales']
            tail=z[arm+'_next'][:,1:]
            other=z[arm+'_restore_next'][:,1:]
            next_record=z['record_next'][:,1:]
            assert tail.shape[1:]==(24,2)
            detail=pd.DataFrame(dict(world=w,arm=arm,day=dates,member=mem,scale=s[:,-1],
                              savings=vol,restored=volr,water=(q[:,1:]-baseline[:,1:]<=TOL).all(1),
                              restored_water=(qr[:,1:]-baseline[:,1:]<=TOL).all(1),
                              nh_end=h[:,-1,1]-rest[:,-1,1],adjacent=keep))
            for label, v in [('original',tail),('restored',other),('record',next_record)]:
                detail.loc[keep,label+'_nh']=v[:,:,0].mean(1)
                detail.loc[keep,label+'_nhmin']=(v[:,:,0]>4).sum(1)*15
                detail.loc[keep,label+'_domin']=(v[:,:,1]>2).sum(1)*15
            rows.append(detail)
            print(w,arm,'block means',s.mean(0).round(4))
    detail=pd.concat(rows,ignore_index=True)
    detail.to_csv(folder/'history_cells.csv',index=False)
    out=[]
    for arm,grp in detail.groupby('arm'):
        paired=grp[grp.adjacent]
        dd=(paired.original_nh-paired.restored_nh).groupby(paired.day).mean()
        lo,hi=interval(dd.to_numpy())
        out.append(dict(world=w,arm=arm,scale=grp.scale.mean(),original=grp.savings.mean(),
                        restored=grp.restored.mean(),lost=grp.savings.mean()-grp.restored.mean(),
                        original_ok=grp.water.sum(),restored_ok=grp.restored_water.sum(),
                        restored_days=int(grp.groupby('day').restored_water.all().sum()),
                        n_days=len(dd),end_nh=paired.nh_end.mean(),next_nh=dd.mean(),lo=lo,hi=hi,
                        next_nhmin=(paired.original_nhmin-paired.restored_nhmin).mean(),
                        next_domin=(paired.original_domin-paired.restored_domin).mean(),
                        next_nh_vs_record=(paired.original_nh-paired.record_nh).mean(),
                        next_restored_vs_record=(paired.restored_nh-paired.record_nh).mean()))
    return pd.DataFrame(out)


def score(root,w):
    folder=root/'e228'/w
    history=prior(folder,w)
    dates,env,floor=f.inputs(root,w,exact=True)
    model=joblib.load(root/'e225/feedback.joblib')
    factors,source=library(w)
    eps=[(d,m) for d in dates for m in range(5)]
    selected=[]
    with np.load(folder/'history.npz') as z:
        assert list(zip(z['day'],z['member']))==eps
        record=metrics(z['record']).reshape(34,5,4)
    for shard in (0,1):
        with np.load(folder/f'bank{shard}.npz') as z:
            sub=dates[shard::2]
            assert list(zip(z['day'],z['member']))==[(d,m) for d in sub for m in range(5)]
            np.testing.assert_array_equal(factors,z['scales'])
            np.testing.assert_array_equal(source,z['source'])
            all_v=z['values'].reshape(17,5,52,4)
            end=z['terminal'].reshape(17,5,52)
            for j,day in enumerate(sub):
                v=all_v[j]
                base=v[:,0]
                feasible=(v[:,:,1:]-base[:,None,1:]<=TOL).all(axis=(0,2))
                terminal_ok=(end[j]<=end[j,:,0:1]+1e-12).all(axis=0)
                other=source!=day
                pools={'free':feasible&other,'fixed':feasible&other&(factors[:,-1]==1),
                       'terminal':feasible&other&terminal_ok}
                arms={a:int(np.where(ok,v[:,:,0].mean(0),np.inf).argmin()) for a,ok in pools.items()}
                arms['neutral']=0
                if day in source:
                    arms['pilot_free'],arms['pilot_fixed'],_=np.flatnonzero(source==day)
                for a,idx in arms.items():
                    if a in pools:
                        # Independent literal filter and enumeration.
                        ids=[i for i in range(52) if source[i]!=day and
                             (a!='fixed' or factors[i,-1]==1) and
                             (a!='terminal' or all(end[j,m,i]<=end[j,m,0]+1e-12 for m in range(5))) and
                             all(np.all(v[m,i,1:]-v[m,0,1:]<=TOL) for m in range(5))]
                        assert idx==min(ids,key=lambda i:sum(v[:,i,0]))
                    for m in range(5):
                        ref=record[dates.index(day),m]
                        q=v[m,idx]
                        selected.append(dict(world=w,day=day,member=m,arm=a,idx=idx,
                                    eligible=int(pools[a].sum()) if a in pools else 1,donor=source[idx],
                                    air=q[0],nh=q[1],nhmin=q[2],domin=q[3],end=end[j,m,idx],
                                    saving=100*(1-q[0]/ref[0]),feedback=100*(1-q[0]/base[m,0]),
                                    dnh=q[1]-ref[1],dnhmin=q[2]-ref[2],ddomin=q[3]-ref[3],
                                    dend=end[j,m,idx]-end[j,m,0]))
    sel=pd.DataFrame(selected).sort_values(['arm','day','member'])
    # Native replays include all choices as well as independent pilot replication.
    env.reset(list(zip(sel.day,sel.member)))
    h,_,_=simulate(env,floor,model,factors[sel.idx.to_numpy(),None])
    np.testing.assert_allclose(metrics(h[:,0]),sel[['air','nh','nhmin','domin']],rtol=0,atol=1e-7)
    np.testing.assert_allclose(h[:,0,-1,1],sel.end,rtol=0,atol=1e-8)
    sel.to_csv(folder/'chosen.csv',index=False)
    rows=[]
    for a,g in sel.groupby('arm'):
        for name,sub in [('all',g),('nonpilot',g[~g.day.isin(dates[::2])])]:
            if sub.empty: continue
            byday=sub.groupby('day').saving.mean().to_numpy()
            lo,hi=interval(byday)
            delta=sub.groupby('member')[['dnh','dnhmin','ddomin']].mean().to_numpy()
            rows.append(dict(world=w,arm=a,subset=name,days=len(byday),saving=byday.mean(),
                             lo=lo,hi=hi,feedback=sub.feedback.mean(),period_ok=(delta<=TOL).all(1).sum(),
                             nonneutral=int(sub.groupby('day').idx.first().ne(0).sum()),end=sub.dend.mean()))
    table=pd.DataFrame(rows)
    table.to_csv(folder/'summary.csv',index=False)
    history.to_csv(folder/'history_summary.csv',index=False)
    print(history.round(4).to_string(index=False))
    print(table.round(4).to_string(index=False))
    print('Native replay verified',len(sel)*95,'selected transitions and all terminal decisions.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('world',choices=('raw','refit'))
    a=p.parse_args()
    score(a.root,a.world)
