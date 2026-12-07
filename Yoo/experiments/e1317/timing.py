"""Evaluate paired one-hour airflow transfers triggered by current water quality."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out = Path(os.getenv('E1317_OUT', root/'e1317'))
arms = ('A','B','U','L')


def simulate(name, smoke):
    subset = slice(1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days, blocks, logged, exo, zone = [z[k][subset] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][subset],days)
        factual = z['factual'][subset]
    model = Dynamics(models[name])
    d,m = np.indices((len(days),5)).reshape(2,-1)
    batch_days = np.tile(d,4)
    members = np.tile(m,4)
    cur, old = logged[batch_days,0], zone[batch_days,0]
    path = np.empty((4,len(d),95,5))
    flows = np.empty_like(path)
    shift = np.zeros((len(d),95))
    for t in range(95):
        raw = zone[d,t]
        total = raw.sum(1)
        if t < 88:
            if t%8 < 4:
                sensor = cur[:len(d)]
                nh = sensor[:,0] > 4
                do = sensor[:,2:].max(1) > 2
                shift[:,t] = .009*total*(nh.astype(int)-do.astype(int))
            else:
                shift[:,t] = np.clip(-shift[:,t-4],-.018*total,.018*total)
        ratio = np.divide(shift[:,t],total,out=np.zeros_like(total),where=total>0)
        flow = np.stack([raw*(.982+ratio[:,None]),raw*(.982-ratio[:,None]),raw*.982,raw])
        flows[:,:,t] = flow
        applied = flow.reshape(-1,5)
        pred = model.step(cur,exo[batch_days,t],applied,old,members)
        cur = np.maximum(0,logged[batch_days,t+1]+(pred-factual[batch_days,members,t]))
        path[:,:,t] = cur.reshape(4,len(d),5)
        old = applied
    path = path.reshape(4,len(days),5,95,5)
    flows = flows.reshape(path.shape)
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(days,z['days'][subset])
        np.testing.assert_array_equal(path[[3,2]],z['states'][:2,subset])
    assert np.isfinite(path).all() and (flows >= 0).all()
    print(name,len(days),'days, L and U exactly replayed.',flush=True)
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=arms,states=path,flows=flows,
                                shift=shift.reshape(len(days),5,95))


def report():
    daily, effects, balance = [], [], []
    for name in models:
        with np.load(out/f'{name}.npz') as z:
            days,blocks,state,flow,shift = [z[k] for k in ('days','blocks','states','flows','shift')]
        # Convert each member-day first, then average members for each date.
        air = flow.sum(axis=(-2,-1))*.25
        nh = 15*(state[...,0]>4).sum(-1)
        do = 15*(state[...,2:]>2).any(-1).sum(-1)
        metrics = np.stack([nh,do,air],axis=-1).mean(2)
        for a,arm in enumerate(arms):
            daily.extend([[name,arm,date,*metrics[a,i]] for i,date in enumerate(days)])
        rng = np.random.default_rng(0)
        groups = [np.where(blocks==b)[0] for b in np.unique(blocks)]
        draw = np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
        for a,b in ((0,3),(0,2),(0,1),(1,2),(1,3)):
            delta = metrics[a]-metrics[b]
            ci = np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
            for j,metric in enumerate(('nh4','max_do','air')):
                effects.append([name,arms[a],arms[b],metric,delta[:,j].mean(),*ci[:,j]])
        first = shift[:,:,:88].reshape(len(days),5,11,8)
        start,end = first[:,:,:,:4],first[:,:,:,4:]
        err = np.abs(start+end)*.25
        balance.append([name,(start>0).sum(),(start<0).sum(),np.sum(np.all(start==0,axis=(2,3))),
                        np.sum(np.all(start==0,axis=(1,2,3))),(err>1e-9).sum(),err.max(),
                        np.max(100*np.abs(air[0]-air[2])/air[2]),np.max(100*np.abs(air[0]-air[1])/air[1]),
                        100*(1-air[0].mean()/air[3].mean()),.25*np.abs(start).sum((2,3)).mean()])
    for table,rows,columns in [
        ('daily',daily,'model arm day nh4 max_do air'),('effects',effects,'model arm base metric delta lo hi'),
        ('balance',balance,'model advance delay inactive_member_days inactive_dates clipped max_pair_error_m3 max_AU_pct max_AB_pct saving_pct transfer_m3_per_day')]:
        pd.DataFrame(rows,columns=columns.split()).to_csv(out/f'{table}.csv',mode='x',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=[*models,'report'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.mode=='report':
        report()
    else:
        simulate(args.mode,args.smoke)
