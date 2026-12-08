"""Replay hourly commands anchored to a clock profile learned before evaluation."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
ARMS = ('B','P','D','S','G','L')
METRICS = ('volume','terminal_nh4','nh4_minutes','do_minutes')
PAIRS = [('P',b) for b in ('L','B','D','S','G')]+[('G','L')]


def plan(offset, limit, increment, nh4):
    target = np.maximum(0,offset+increment)
    return np.where(nh4>4,target,np.minimum(target,limit))


def smoke():
    np.testing.assert_equal(plan(4,5,np.array([2,2,-8]),np.array([4,5,3])),[5,6,0])


def run(out):
    out.mkdir(exist_ok=False)
    with np.load(ROOT/'e1287/inputs.npz') as raw:
        order=raw['days'].argsort()
        days,q,exo=[raw[k][order] for k in ('days','zone','exo')]
    rows,counts=[],[]
    for f in range(3):
        with np.load(ROOT/f'e1332/fold{f}.npz') as src:
            train=days.searchsorted(src['train'])
        training=q[train]
        profile=training.sum(-1).mean(0)
        with np.load(ROOT/f'e1343/fold{f}.npz') as src:
            dates,u=src['dates'],src['u']
            air0,airL=src['air'][[3,4]]
            delta=src['targets'][3]-air0[:,3].sum(-1)
            archived=src['second'][[3,4]]
        with np.load(ROOT/f'e1342/fold{f}.npz') as src:
            np.testing.assert_equal(src['dates'],dates)
            np.testing.assert_equal(src['u'],u)
            first=src['paths'][[0,1],3,:,:4]
        v=u+4; d=days.searchsorted(dates)
        assert max(days[train]) < min(dates)
        phases=np.unique(v)
        nh=first[0,:,2,0]; own=air0[:,3]; total=own.sum(1)
        shares=np.divide(own,total[:,None],out=np.full_like(own,.2),where=total[:,None]>0)
        proposed=plan(profile[v-1],profile[v],delta,nh)
        level={'P':proposed,'D':plan(profile[phases-1].mean(),profile[phases].mean(),delta,nh),
               'S':profile[v],'G':np.where(nh<=4,np.minimum(proposed,total),proposed)}
        bank,upper=joblib.load(ROOT/f'e1322/models{f}.joblib')
        schedules,paths=[],[]
        for arm in ARMS:
            if arm=='L':
                air=airL
            elif arm=='B':
                air=air0
            else:
                cmd=shares*level[arm][:,None]
                air=np.concatenate((air0[:,:4],np.repeat(cmd[:,None],4,axis=1)),axis=1)
            state=first[int(arm=='L'),:,-1]; previous=air[:,3]
            steps=[]
            for j in range(4):
                cmd=air[:,4+j]
                x=features(state,exo[d,v+j+1],cmd,previous)
                state=np.clip(state+np.column_stack([reg.predict(x) for reg in bank[1]]),0,upper)
                steps.append(state); previous=cmd
            path=np.stack(steps,axis=1)
            schedules.append(air); paths.append(path)
            metrics=np.column_stack((air.sum((1,2))/4,path[:,-1,0],(path[...,0]>4).sum(1)*15,
                                     (path[...,2:]>2).any(-1).sum(1)*15))
            for date in np.unique(dates):
                rows.append((f,date,arm,*metrics[dates==date].mean(0)))
            low,high=training.min((0,1)),training.max((0,1))
            outside=((air[:,4:]<low)|(air[:,4:]>high)).any((1,2))
            change=air[:,4].sum(1)-air[:,3].sum(1)
            # Logged schedules use their own water state and last applied command.
            recent_nh=first[int(arm=='L'),:,2,0]
            counts.append((f,arm,len(u),outside.sum(),((change>1e-8)&(recent_nh<=4)).sum()))
        np.testing.assert_equal(np.array(paths)[[0,5]],archived)
        np.savez_compressed(out/f'fold{f}.npz',dates=dates,u=u,train=days[train],profile=profile,
                            arms=ARMS,air=schedules,second=paths)
    daily=pd.DataFrame(rows,columns=['fold','date','arm',*METRICS])
    daily.to_csv(out/'daily.csv',index=False)
    support=pd.DataFrame(counts,columns='fold arm pairs outside low_nh_increase'.split())
    support.to_csv(out/'support.csv',index=False)
    starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
    blocks=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    records=[]
    for metric in METRICS:
        frame=daily.pivot(index=['fold','date'],columns='arm',values=metric)
        for a,b in PAIRS:
            effect=(frame[a]-frame[b]).to_numpy()
            records.append((metric,a,b,effect.mean(),*np.quantile(effect[blocks].mean(1),[.025,.975])))
    table=pd.DataFrame(records,columns='metric arm base mean lo hi'.split())
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))
    print(support.groupby('arm').sum())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1345')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
