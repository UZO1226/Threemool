"""Replay logged zone flows at 15, 30 and 60 minute resolution."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from surrogate_dw import features

ROOT=Path('/home/jio/fcsrl_src/results')
ARMS=('F','A','B','L','AF','FA')
PAIRS=(('A','F'),('B','A'),('F','L'),('A','L'),('B','L'),('AF','F'),('FA','F'))
METRICS=('volume','terminal_nh4','nh4_minutes','do_minutes','terminal_error',
         'nh4_minutes_error','do_minutes_error')


def smooth(logged,width):
    windows,steps,zones=logged.shape
    blocks=logged.reshape(windows,steps//width,width,zones)
    return blocks.mean(axis=2).repeat(width,axis=1)


def smoke():
    logged=np.arange(80.).reshape(2,8,5)
    for width in (2,4):
        air=smooth(logged,width)
        np.testing.assert_allclose(air[:,0],logged[:,:width].mean(1))
        np.testing.assert_allclose(air[:,width],logged[:,width:2*width].mean(1))
        np.testing.assert_allclose(air.reshape(2,2,4,5).sum(2),
                                   logged.reshape(2,2,4,5).sum(2))


def run(out):
    out.mkdir(exist_ok=False)
    with np.load(ROOT/'e1287/inputs.npz') as raw:
        order=raw['days'].argsort()
        days,flow,state,exo=[raw[k][order] for k in ('days','zone','state','exo')]
    rows,support=[],[]
    for f in range(3):
        with np.load(ROOT/f'e1347/fold{f}.npz') as old:
            train=days.searchsorted(old['train'])
            dates,u=old['dates'],old['u']
            archived=old['paths'][[0,4]]
            forecast=old['air'][0]
        assert max(days[train])<min(dates)
        d=days.searchsorted(dates)
        current=flow[d,u]
        t=u[:,None]+np.arange(1,9)
        logged=flow[d[:,None],t]
        hourly=smooth(logged,4)
        half_hour=smooth(logged,2)
        schedules=np.stack([forecast,hourly,half_hour,logged,
                            np.concatenate([hourly[:,:4],forecast[:,4:]],axis=1),
                            np.concatenate([forecast[:,:4],hourly[:,4:]],axis=1)])
        reference=archived[1]
        ref_nh=(reference[...,0]>4).sum(1)*15
        ref_do=(reference[...,2:]>2).any(-1).sum(1)*15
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
            values=np.column_stack((air.sum((1,2))/4,p[:,-1,0],nh.sum(1),do.sum(1),
                                    abs(p[:,-1,0]-reference[:,-1,0]),abs(nh.sum(1)-ref_nh),
                                    abs(do.sum(1)-ref_do)))
            for date in np.unique(dates):
                rows.append((f,date,arm,*values[dates==date].mean(0)))
            outside=((air<low-1e-10)|(air>high+1e-10)).any(2)
            support.append((f,arm,len(u),outside[:,:4].any(1).sum(),outside[:,4:].any(1).sum(),
                            outside.any(1).sum()))
        paths=np.stack(paths)
        np.testing.assert_equal(paths[[0,3]],archived)
        np.savez_compressed(out/f'fold{f}.npz',dates=dates,u=u,train=days[train],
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
        for label,series in terms.items():
            diff=series.to_numpy()
            lines.append((metric,label,diff.mean(),*np.quantile(diff[blocks].mean(1),[.025,.975])))
    table=pd.DataFrame(lines,columns='metric contrast mean lo hi'.split())
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1348')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
