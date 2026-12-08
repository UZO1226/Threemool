"""Replay two hours with a historical zone clock, matched totals and logged commands."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from surrogate_dw import features

ROOT=Path('/home/jio/fcsrl_src/results')
ARMS=('ZZ','CC','LL','ZL','LZ','GS')
PAIRS=(('ZZ','LL'),('ZZ','CC'),('ZZ','GS'),('ZL','LL'),('LZ','LL'))
METRICS=('volume','air1','air2','terminal_nh4','nh4_minutes','do_minutes','nh4_second','do_second')


def clocks(profile,u,start_flow):
    zone=np.repeat(np.stack([profile[u],profile[u+4]],axis=1),4,axis=1)
    total=start_flow.sum(1,keepdims=True)
    shares=np.divide(start_flow,total,out=np.full_like(start_flow,.2),where=total>0)
    matched=zone.sum(2,keepdims=True)*shares[:,None]
    return zone,matched


def smoke():
    profile=np.arange(50.).reshape(10,5)
    z,c=clocks(profile,np.array([1,3]),np.array([[0.,1,2,0,0],[0.,0,0,0,0]]))
    np.testing.assert_equal(z[:,4],profile[[5,7]])
    np.testing.assert_allclose(z.sum(2),c.sum(2))
    np.testing.assert_allclose(c[0,0],profile[1].sum()*np.array([0,1,2,0,0])/3)


def run(out):
    out.mkdir(exist_ok=False)
    with np.load(ROOT/'e1287/inputs.npz') as raw:
        order=raw['days'].argsort()
        days,flow,state,exo=[raw[k][order] for k in ('days','zone','state','exo')]
    rows,support=[],[]
    for f in range(3):
        with np.load(ROOT/f'e1332/fold{f}.npz') as old:
            train=days.searchsorted(old['train'])
        with np.load(ROOT/f'e1345/fold{f}.npz') as old:
            dates,u=old['dates'],old['u']
            gs=old['air'][3]
            archived=old['second'][[5,3]]
        assert max(days[train])<min(dates)
        d=days.searchsorted(dates)
        current=flow[d,u]
        t=u[:,None]+np.arange(1,9)
        logged=flow[d[:,None],t]
        profile=flow[train].mean(0)
        z,c=clocks(profile,u,current)
        schedules=np.stack([z,c,logged,np.concatenate((z[:,:4],logged[:,4:]),axis=1),
                            np.concatenate((logged[:,:4],z[:,4:]),axis=1),gs])
        bank,upper=joblib.load(ROOT/f'e1322/models{f}.joblib')
        low,high=flow[train].min((0,1)),flow[train].max((0,1))
        paths=[]
        for arm,air in zip(ARMS,schedules):
            st,previous=state[d,u+1],current
            steps=[]
            for h in range(8):
                inp=features(st,exo[d,t[:,h]],air[:,h],previous)
                st=np.clip(st+np.column_stack([reg.predict(inp) for reg in bank[1]]),0,upper)
                steps.append(st); previous=air[:,h]
            p=np.stack(steps,axis=1)
            paths.append(p)
            nh=(p[...,0]>4)*15; do=(p[...,2:]>2).any(-1)*15
            first=air[:,:4].sum((1,2))/4; second=air[:,4:].sum((1,2))/4
            values=np.column_stack((first+second,first,second,p[:,-1,0],nh.sum(1),do.sum(1),
                                     nh[:,4:].sum(1),do[:,4:].sum(1)))
            for date in np.unique(dates):
                rows.append((f,date,arm,*values[dates==date].mean(0)))
            outside=((air<low-1e-10)|(air>high+1e-10)).any(2)
            support.append((f,arm,len(u),outside[:,:4].any(1).sum(),outside[:,4:].any(1).sum(),
                            outside.any(1).sum()))
        paths=np.stack(paths)
        np.testing.assert_equal(paths[[2,5],:,4:],archived)
        np.savez_compressed(out/f'fold{f}.npz',dates=dates,u=u,train=days[train],profile=profile,
                            arms=ARMS,air=schedules,paths=paths)
    daily=pd.DataFrame(rows,columns=['fold','date','arm',*METRICS])
    daily.to_csv(out/'daily.csv',index=False)
    pd.DataFrame(support,columns='fold arm pairs first second either'.split()).to_csv(out/'support.csv',index=False)
    starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
    blocks=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    lines=[]
    for metric in METRICS:
        frame=daily.pivot(index=['fold','date'],columns='arm',values=metric)
        terms={a+'-'+b:frame[a]-frame[b] for a,b in PAIRS}
        terms['interaction']=frame.ZZ-frame.ZL-frame.LZ+frame.LL
        for label,series in terms.items():
            diff=series.to_numpy()
            lines.append((metric,label,diff.mean(),*np.quantile(diff[blocks].mean(1),[.025,.975])))
    table=pd.DataFrame(lines,columns='metric contrast mean lo hi'.split())
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1346')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
