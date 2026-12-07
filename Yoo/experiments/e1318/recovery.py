"""Repay a bounded aeration transfer after fixed times or measured NH4 recovery."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, root, models

out = Path(os.getenv('E1318_OUT',root/'e1318'))
arms = ('H','F4','F12','X','U','L')
pairs = (('H','L'),('H','U'),('H','F4'),('H','F12'),('H','X'),('F4','U'),('F12','U'))


def simulate(name,smoke):
    sl = slice(1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,obs,exo,zone = [z[k][sl] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sl],days)
        factual = z['factual'][sl]
    dyn = Dynamics(models[name])
    d,m = np.indices((len(days),5)).reshape(2,-1)
    n = len(d)
    day,member = np.tile(d,6),np.tile(m,6)
    cur,prev = obs[day,0],zone[day,0]
    shape = (6,len(days),5,95,5)
    states,flows = np.empty(shape),np.empty(shape)
    # A balance is signed volume above U, in cubic metres.
    balance = np.zeros((3,n))
    since = np.full((3,n),-1)
    paying = np.zeros((3,n),bool)
    policy = np.arange(3)[:,None]
    events = np.zeros((3,n,95),np.int8)  # +1/-1 open; +2/-2 first repay; +3/-3 later repay (sign of opening).
    for t in range(95):
        raw = zone[d,t]
        volume = .25*raw.sum(1)
        sensor = cur[:3*n].reshape(3,n,5)
        nh = sensor[:,:,0]>4
        do = sensor[:,:,2:].max(-1)>2
        idle = since<0
        opening = idle & (t<=78) & (volume>0) & (nh!=do)
        age = t-since
        due = (balance<0) | (policy==1) | ((policy==0)&~nh) | (age>=12)
        start_pay = ~idle & ~paying & (age>=4) & due
        repay = paying | start_pay
        direction = np.sign(balance)
        change = np.where(opening,.009*volume*(nh.astype(int)-do.astype(int)),0.)
        change -= np.where(repay,direction*np.minimum(abs(balance),.018*volume),0.)
        events[:,:,t] = np.where(opening,np.sign(change),np.where(start_pay,2*direction,np.where(paying,3*direction,0)))
        since = np.where(opening,t,since)
        balance += change
        since = np.where(balance==0,-1,since)
        paying = repay & (balance!=0)
        ratio = np.divide(change,volume,out=np.zeros_like(change),where=volume>0)
        mult = np.vstack((.982+ratio,.982-ratio[0],np.full(n,.982),np.ones(n)))
        applied = (mult[:,:,None]*raw).reshape(-1,5)
        pred = dyn.step(cur,exo[day,t],applied,prev,member)
        cur = np.maximum(0,obs[day,t+1]+(pred-factual[day,member,t]))
        prev = applied
        flows[:,:,:,t] = applied.reshape(6,len(days),5,5)
        states[:,:,:,t] = cur.reshape(6,len(days),5,5)
    assert np.isfinite(states).all()
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][sl],days)
        np.testing.assert_array_equal(states[[5,4]],z['states'][:2,sl])
    print(name,'days',len(days),'max terminal m3',abs(balance).max(),flush=True)
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=arms,states=states,flows=flows,
                                events=events.reshape(3,len(days),5,95),terminal=balance.reshape(3,len(days),5))


def report():
    daily,effects,mechanism,repayments = [],[],[],[]
    for name in models:
        with np.load(out/f'{name}.npz') as z:
            days,blocks,state,flow,event,terminal = [z[k] for k in ('days','blocks','states','flows','events','terminal')]
        air = .25*flow.sum((-2,-1))
        nh = 15*(state[...,0]>4).sum(-1)
        do = 15*(state[...,2:]>2).any(-1).sum(-1)
        metrics = np.stack([nh,do,air],axis=-1).mean(2)
        for a,arm in enumerate(arms):
            daily.extend([[name,arm,date,*metrics[a,i]] for i,date in enumerate(days)])
        rng = np.random.default_rng(0)
        groups = [np.flatnonzero(blocks==b) for b in np.unique(blocks)]
        draw = np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
        for left,right in pairs:
            a,b = arms.index(left),arms.index(right)
            delta = metrics[a]-metrics[b]
            ci = np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
            gap = np.max(100*abs(air[a]-air[b])/air[b])
            for j,metric in enumerate(('nh4','max_do','air')):
                effects.append([name,left,right,metric,delta[:,j].mean(),*ci[:,j],gap])
        for a,arm in enumerate(arms[:3]):
            start = abs(event[a])==1
            opening_time = np.maximum.accumulate(np.where(start,np.arange(95),-1),axis=2)
            d,m,t = np.nonzero(abs(event[a])==2)
            sign = np.sign(event[a,d,m,t])
            lag = t-opening_time[d,m,t]
            high = state[a,d,m,t-1,0]>4
            for i in range(len(t)):
                repayments.append([name,arm,days[d[i]],m[i],opening_time[d[i],m[i],t[i]],t[i],sign[i],lag[i],int(high[i])])
            extra = .25*(flow[a]-flow[4]).sum(-1)
            advance = sign==1
            mechanism.append([name,arm,(event[a]==1).sum(),(event[a]==-1).sum(),(start.sum((1,2))>0).sum(),
                              abs(extra*start).sum(-1).mean(),advance.sum(),high[advance].sum(),
                              np.mean(lag[advance]),(lag[advance]==12).sum(),abs(terminal[a]).max()])
    for file,rows,cols in [
        ('daily',daily,'model arm day nh4 max_do air'),
        ('effects',effects,'model arm base metric delta lo hi max_air_gap_pct'),
        ('mechanism',mechanism,'model arm advances delays active_dates moved_m3_day repaid_advances high_nh4 mean_lag_steps lag12 terminal_max_m3'),
        ('repayments',repayments,'model arm day member opened first_repayment direction lag nh4_high')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{file}.csv',index=False,mode='x')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=[*models,'report'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.mode=='report':
        report()
    else:
        simulate(args.mode,args.smoke)
