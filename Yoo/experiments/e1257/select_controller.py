"""Choose one whole-day controller using the first measured NH4 and a fixed split."""
import csv
import json
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1252'))
from controllers import ABAC, experiment

root = experiment.root
out = Path(os.getenv('E1257_OUT',root/'e1257'))
arms = ('A','M','Y','B')
sets = {'feedback':arms[:2], 'with_actor':arms[:3], 'full':arms, 'constant':arms}
tol = 1e-8


def source(world, date_slice):
    with np.load(root/'e1252'/f'{world}.npz') as data:
        days = data['day'][date_slice]
        values = {a:data[a].reshape(33,5,95,3)[date_slice] for a in ('A','Y','B')}
    with np.load(root/'e1256'/f'{world}_M.npz') as data:
        np.testing.assert_array_equal(data['day'][date_slice],days)
        values['M'] = data['trace'].reshape(33,5,95,5)[date_slice,:,:,:3]
    return days, np.stack([values[a] for a in arms],axis=1)


def choices(rule, high):
    return np.where(high,arms.index(rule[1]),arms.index(rule[0]))


def days_for(bank, high, rule):
    return bank[:, np.arange(len(high)), choices(rule,high)]


def compare(selected, base):
    avg,ref = selected.mean(1),base.mean(1)
    return np.column_stack((100*(1-avg[:,0]/ref[:,0]),avg[:,1:]-ref[:,1:]))


def enumerate_rules(bank, high, eligible, constant=False, fit=True):
    ref = bank[:,:,0]
    best, best_saving = ('A','A'),0.
    results = []
    for rule in product(eligible,repeat=2):
        if constant and rule[0]!=rule[1]:
            continue
        if fit and not constant and ((not high.any() and rule[1]!='A') or
                                     (high.all() and rule[0]!='A')):
            continue
        metrics = compare(days_for(bank,high,rule),ref)
        feasible = np.all(metrics[:,1:]<=tol)
        saving = metrics[:,0].min()
        results.append((rule,metrics))
        if feasible and saving>best_saving+tol:
            best,best_saving=rule,saving
    return best,results


def smoke():
    bank=np.ones((2,2,4,3))
    high=np.array([False,False])
    assert enumerate_rules(bank,high,arms)[0]==('A','A')
    bank[:,:,1,0]=.95
    bank[:,:,2,0]=.5
    bank[1,:,2,2]=2
    assert enumerate_rules(bank,high,arms)[0]==('M','A')


def build(period, dates, records):
    sl=slice(0,16) if period=='early' else slice(16,None)
    selected=list(dates[sl])
    high=np.array([np.float32(records[d]['state'][0,0])>4 for d in selected])
    worlds=[]
    for world in experiment.WORLDS:
        day,tr=source(world,sl)
        np.testing.assert_array_equal(day,selected)
        air=tr[:,:,:,:,0].sum(3)*.25
        nh=(tr[:,:,:,:,1]>4).sum(3)*15
        do=(tr[:,:,:,:,2]>2).sum(3)*15
        worlds.append(np.stack((air,nh,do),axis=-1).mean(2))
    return np.stack(worlds),high


def select():
    smoke()
    out.mkdir(parents=True,exist_ok=False)
    split,records=experiment.load_development(None)
    dates=split['train'][148:161]+split['train'][168:188]
    bank,high=build('early',dates,records)
    fixed={name:enumerate_rules(bank,high,eligible,name=='constant')[0]
           for name,eligible in sets.items()}
    lock=dict(rules=fixed,fit_dates=dates[:16],high_dates=int(high.sum()))
    with (out/'selection.json').open('x') as f:
        json.dump(lock,f,indent=2)
    rows=[]
    grid=[]
    for period in ('early','late'):
        bank,high=build(period,dates,records)
        rules_and_metrics=enumerate_rules(bank,high,arms,fit=False)[1]
        for rule,metrics in rules_and_metrics:
            for world,m in zip(experiment.WORLDS,metrics):
                grid.append([period,world,*rule,*m])
        for name,rule in fixed.items():
            for refname,ref in [('A',('A','A')),('feedback',fixed['feedback']),('with_actor',fixed['with_actor'])]:
                metrics=compare(days_for(bank,high,rule),days_for(bank,high,ref))
                for world,(saved,nh,do) in zip(experiment.WORLDS,metrics):
                    rows.append([period,world,name,*rule,len(high),int(high.sum()),refname,
                                 saved,nh,do,saved>=1-tol and max(nh,do)<=tol])
    for file,header,table in [
        ('scores.csv','period world family low high days high_days ref saved_pct nh4_delta do_delta passed',rows),
        ('grid.csv','period world low high saved_pct nh4_delta do_delta',grid)]:
        with (out/file).open('w') as f:
            w=csv.writer(f)
            w.writerow(header.split())
            w.writerows(table)


@torch.no_grad()
def replay(world):
    lock=json.loads((out/'selection.json').read_text())
    rule=lock['rules']['full']
    experiment.initialize()
    dates=experiment.dates[16:]
    env=experiment.fast.BatchEnv({d:experiment.records[d] for d in dates},
                                 experiment.fast.FastDynamics(experiment.WORLDS[world]))
    obs=env.reset(list(product(dates,range(5))))
    idx=choices(rule,obs[:,0]>4)
    days,original=source(world,slice(16,None))
    np.testing.assert_array_equal(days,dates)
    original=original[np.arange(len(days)),idx.reshape(-1,5)[:,0]].reshape(-1,95,3)
    expected=np.repeat([np.float32(experiment.records[d]['state'][0,0])>4 for d in days],5)
    np.testing.assert_array_equal(obs[:,0]>4,expected)
    shield=experiment.ctl.brake(experiment.shield_model)
    pi=ABAC(env,3.2,4000.,1600.)
    pi.sp=np.where(idx==1,3.2+(3.5-3.2)*44/95,3.2)
    trace=[]
    for _ in range(env.T):
        proposed=pi(obs)
        if np.any(idx==2):
            mask=idx==2
            proposed[mask]=experiment.policy.act_det(obs)[:,0][mask]
        if np.any(idx==3):
            mask=idx==3
            candidates,best=experiment.candidates(obs)
            proposed[mask]=candidates[np.arange(len(obs)),best][mask]
        action,_=shield(obs,proposed,env)
        obs,_,_,done,info=env.step(action)
        trace.append(np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1))))
    trace=np.stack(trace,axis=1)
    assert done and trace.shape==original.shape and np.isfinite(trace).all()
    np.savez_compressed(out/f'replay_{world}.npz',trace=trace,days=days,controller=idx)
    # Archive and fresh simulation use the same controller on each selected day.
    np.testing.assert_allclose(trace,original,atol=1e-6,rtol=0)
    print(world,'replay verified',np.abs(trace-original).max(),flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        select()
    else:
        replay(sys.argv[1])
