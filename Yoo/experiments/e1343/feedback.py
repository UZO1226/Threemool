"""Recompute the second hourly command with simulated sensor and flow histories."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
ARMS = ('K','T','Q','B','L')
PAIRS = (('B','L'),('B','K'),('T','K'),('Q','T'),('B','Q'))
METRICS = ('volume','terminal_nh4','nh4_minutes','do_minutes')


def inputs(history, exo, previous, current):
    last = current[:,[0,2,3,4]]
    delta = (current-previous)[:,[0,2,3,4]]
    return np.column_stack((history[:,:4].reshape(len(history),-1),exo,
                            history[:,4].sum(1)-history[:,3].sum(1),last,delta))


def decide(current, target, nh4):
    total = current.sum(1)
    shares = np.divide(current,total[:,None],out=np.full_like(current,.2),where=total[:,None]>0)
    proposal = shares*np.maximum(target,0)[:,None]
    accept = (proposal.sum(1)<total) | (nh4>4)
    return np.where(accept[:,None],proposal,current)


def smoke():
    current=np.ones((3,5))
    np.testing.assert_equal(decide(current,np.array([0.,10,10]),np.array([1,4,5]))[:,0],[0,1,2])
    h=np.broadcast_to(np.arange(5.)[None,:,None],(1,5,5))
    x=inputs(h,np.zeros((1,9)),np.zeros((1,5)),np.ones((1,5)))
    np.testing.assert_equal(x[0,29:], [5]+[1]*8)


def run(out):
    out.mkdir(exist_ok=False)
    with np.load(ROOT/'e1287/inputs.npz') as src:
        order=src['days'].argsort()
        days,flow,state,exo=[src[k][order] for k in ('days','zone','state','exo')]
    rows,counts=[],[]
    for fold in range(3):
        with np.load(ROOT/f'e1332/fold{fold}.npz') as base:
            train=days.searchsorted(base['train'])
        td=np.repeat(train,85); t=np.tile(np.arange(7,92),len(train))
        history=flow[td[:,None],t[:,None]+np.arange(-4,1)]
        x=inputs(history,exo[td,t-1],state[td,t-1],state[td,t])
        future=flow[td[:,None],t[:,None]+np.arange(1,5)].sum(2)
        avg=future.mean(1)
        y=np.column_stack((avg-history[:,3].sum(1),future[:,0]-avg))
        mu,sd=x.mean(0),x.std(0)
        sd[np.ptp(x,axis=0)==0]=1
        model=Ridge(alpha=1,solver='svd').fit((x-mu)/sd,y)
        with np.load(ROOT/f'e1342/fold{fold}.npz') as src:
            dates,u=src['dates'],src['u']
            first=src['paths'][0,3,:,:4]
            archived_air=src['air']
            logged=src['paths'][1,3,:,4:]
        d=days.searchsorted(dates); v=u+4
        hist=flow[d[:,None],v[:,None]+np.arange(-4,1)]
        simulated=np.concatenate((hist[:,:1],archived_air[0,:,:4]),axis=1)
        durations,paths,targets=[],[],[]
        bank,upper=joblib.load(ROOT/f'e1322/models{fold}.joblib')
        lo,hi=flow[train].min((0,1)),flow[train].max((0,1))
        for arm in ARMS:
            if arm=='L':
                schedule=archived_air[1]
                paths.append(logged)
            else:
                q=simulated if arm in ('Q','B') else hist
                old,now=(first[:,1],first[:,2]) if arm=='B' else (state[d,v-1],state[d,v])
                x=inputs(q,exo[d,v-1],old,now)
                target=q[:,3].sum(1)+model.predict((x-mu)/sd)[:,0]
                targets.append(target)
                gate=state[d,v,0] if arm=='K' else first[:,2,0]
                cmd=decide(q[:,4],target,gate)
                if arm=='K':
                    np.testing.assert_allclose(cmd,archived_air[0,:,4],rtol=0,atol=1e-8)
                    cmd=archived_air[0,:,4]
                if arm=='T':
                    # Copy unchanged recorded proposals exactly for state-tree threshold comparisons.
                    with np.load(ROOT/f'e1341/fold{fold}.npz') as source:
                        idx=np.flatnonzero(source['u']!=87)+1
                        hold,water=source['air'][[0,1]][:,idx,0]
                    actual=np.where(((water.sum(1)<hold.sum(1))|(gate>4))[:,None],water,hold)
                    np.testing.assert_allclose(cmd,actual,rtol=0,atol=1e-8)
                    cmd=actual
                schedule=np.concatenate((archived_air[0,:,:4],np.repeat(cmd[:,None],4,axis=1)),axis=1)
                prev=schedule[:,3]; s=first[:,-1]; second=[]
                for j in range(4):
                    x=features(s,exo[d,v+1+j],cmd,prev)
                    s=np.clip(s+np.column_stack([reg.predict(x) for reg in bank[1]]),0,upper)
                    second.append(s); prev=cmd
                paths.append(np.stack(second,axis=1))
                altered=(abs(cmd-archived_air[0,:,4]).max(1)>1e-8).sum()
                admitted=((target>q[:,4].sum(1))&(gate>4)).sum()
                counts.append((fold,arm,len(u),altered,admitted,((cmd<lo)|(cmd>hi)).any(1).sum()))
            durations.append(schedule)
            p=paths[-1]
            metrics=np.column_stack((schedule.sum((1,2))/4,p[:,-1,0],
                                     (p[...,0]>4).sum(1)*15,(p[...,2:]>2).any(-1).sum(1)*15))
            for date in np.unique(dates):
                rows.append((fold,date,arm,*metrics[dates==date].mean(0)))
        np.savez_compressed(out/f'fold{fold}.npz',dates=dates,u=u,arms=ARMS,air=durations,
                            second=paths,targets=targets)
    daily=pd.DataFrame(rows,columns=['fold','date','arm',*METRICS])
    daily.to_csv(out/'daily.csv',index=False)
    pd.DataFrame(counts,columns='fold arm pairs changed admitted outside'.split()).to_csv(out/'decisions.csv',index=False)
    starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
    indices=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    lines=[]
    for metric in METRICS:
        frame=daily.pivot(index=['fold','date'],columns='arm',values=metric)
        for a,b in PAIRS:
            delta=(frame[a]-frame[b]).to_numpy()
            lines.append((metric,a,b,delta.mean(),*np.quantile(delta[indices].mean(1),[.025,.975])))
    table=pd.DataFrame(lines,columns='metric arm base mean lo hi'.split())
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1343')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
