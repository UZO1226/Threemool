"""Replay hourly order perturbations and score them against recorded water quality."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from surrogate_dw import features

ROOT=Path('/home/jio/fcsrl_src/results')
ARMS=('L','P','H','R')
METRICS=('nh4_mae','do_mae','terminal_nh4_error','terminal_do_error',
         'nh4_disagree_minutes','do_disagree_minutes','nh4_path_change','do_path_change')


def schedules_from(logged):
    sequence=np.arange(8)
    return np.stack([logged[:,sequence ^ mask] for mask in range(4)])


def smoke():
    x=np.arange(80).reshape(2,8,5)
    schedules=schedules_from(x)
    np.testing.assert_equal(schedules[1,0,:,0],x[0,[1,0,3,2,5,4,7,6],0])
    np.testing.assert_equal(schedules[2,1,:,4],x[1,[2,3,0,1,6,7,4,5],4])
    np.testing.assert_equal(schedules[3],x[:,[3,2,1,0,7,6,5,4]])


def run(out):
    out.mkdir(exist_ok=False)
    with np.load(ROOT/'e1287/inputs.npz') as raw:
        order=raw['days'].argsort()
        days,flow,state,exo=[raw[k][order] for k in ('days','zone','state','exo')]
    rows,support=[],[]
    for f in range(3):
        with np.load(ROOT/f'e1348/fold{f}.npz') as old:
            train=days.searchsorted(old['train'])
            dates,u=old['dates'],old['u']
            reference=old['paths'][3]
        assert max(days[train])<min(dates)
        d=days.searchsorted(dates)
        current=flow[d,u]
        t=u[:,None]+np.arange(1,9)
        logged=flow[d[:,None],t]
        schedules=schedules_from(logged)
        observed=state[d[:,None],t+1]
        obs_nh=observed[...,0]
        obs_do=observed[...,2:].max(-1)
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
            nh=p[...,0]
            do=p[...,2:].max(-1)
            nh_error=np.abs(nh-obs_nh)
            do_error=np.abs(do-obs_do)
            values=np.column_stack((nh_error.mean(1),do_error.mean(1),
                                    nh_error[:,-1],do_error[:,-1],
                                    ((nh>4)!=(obs_nh>4)).sum(1)*15,
                                    ((do>2)!=(obs_do>2)).sum(1)*15,
                                    abs(nh-reference[...,0]).mean(1),
                                    abs(do-reference[...,2:].max(-1)).mean(1)))
            for date in np.unique(dates):
                rows.append((f,date,arm,*values[dates==date].mean(0)))
            outside=((air<low-1e-10)|(air>high+1e-10)).any(2)
            support.append((f,arm,len(u),outside[:,:4].any(1).sum(),outside[:,4:].any(1).sum(),
                            outside.any(1).sum()))
        paths=np.stack(paths)
        np.testing.assert_equal(paths[0],reference)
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
        terms={a+'-L':frame[a]-frame.L for a in ('P','H','R')}
        terms['interaction']=frame.R-frame.P-frame.H+frame.L
        for label,series in terms.items():
            diff=series.to_numpy()
            lines.append((metric,label,diff.mean(),*np.quantile(diff[blocks].mean(1),[.025,.975])))
    table=pd.DataFrame(lines,columns='metric contrast mean lo hi'.split())
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1349')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
