"""Propagate nitrogen while independently choosing aeration and lagged DO paths."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out = Path(os.getenv('E1321_OUT',root/'e1321'))
names = ('legacy','mapped')
cells = ('00','10','01','11')


def run(evaluator, smoke):
    with np.load(root/'e1287/inputs.npz') as z:
        obs,exo,zone,days,blocks = [z[k] for k in ('state','exo','zone','days','blocks')]
    factual = np.load(root/f'e1287/{evaluator}.npz')['factual']
    archive = np.load(root/f'e1320/{evaluator}.npz')
    np.testing.assert_array_equal(archive['days'],days)
    np.testing.assert_array_equal(archive['sources'],names)
    state_paths = archive['states']
    dyn = Dynamics(models[evaluator])
    for si,source in enumerate(names):
        s = state_paths[si]
        with np.load(root/f'e1319/{source}.npz') as z:
            opening,flows = z['opening'],z['flows']
            np.testing.assert_array_equal(z['days'],days)
            np.testing.assert_array_equal(z['arms'][:-1],archive['arms'])
        rows = np.argwhere(opening>=0)
        if smoke: rows = rows[:1]
        day = np.repeat(rows[:,0],9)
        member = np.repeat(rows[:,1],9)
        lag = np.tile(np.arange(4,13),len(rows))
        d,m = np.tile(day,4),np.tile(member,4)
        candidate = np.tile(lag-2,4)
        cell = np.repeat(np.arange(4),len(day))
        action = np.where(np.isin(cell,[1,3]),candidate,0)
        oxygen = np.where(cell>=2,candidate,0)
        nitrogen = obs[d,0,:2].copy()
        previous = zone[d,0]
        paths = np.empty((4,len(day),95,2))
        for t in range(95):
            do = s[oxygen,d,m,t-1,2:] if t else obs[d,0,2:]
            state = np.column_stack((nitrogen,do))
            cmd = flows[action,d,m,t]
            pred = dyn.step(state,exo[d,t],cmd,previous,m)[:,:2]
            nitrogen = np.maximum(0,obs[d,t+1,:2]+(pred-factual[d,m,t,:2]))
            paths[:,:,t] = nitrogen.reshape(4,len(day),2)
            previous = cmd
        np.testing.assert_array_equal(paths[0],s[0,day,member,:,:2])
        np.testing.assert_array_equal(paths[3],s[lag-2,day,member,:,:2])
        np.testing.assert_array_equal(paths[[0,1],:,0],paths[[2,3],:,0])
        print(source,evaluator,len(day),'candidates, endpoints reproduced',flush=True)
        if not smoke:
            with (out/f'{source}_{evaluator}.npz').open('xb') as f:
                np.savez_compressed(f,days=days,blocks=blocks,day=day,member=member,lag=lag,cells=cells,nitrogen=paths)


def report():
    selection = np.load(root/'e1320/selection.npz')['chosen']
    detail,summary,dated = [],[],[]
    for si,source in enumerate(names):
        pairs=[]
        for ev in names:
            with np.load(out/f'{source}_{ev}.npz') as z:
                day,member,lag,days,blocks = [z[k] for k in ('day','member','lag','days','blocks')]
                y = 15*(z['nitrogen'][...,0]>4).sum(-1)
            a = ((y[1]-y[0])+(y[3]-y[2]))/2
            b = ((y[2]-y[0])+(y[3]-y[1]))/2
            effect = y[3]-y[0]
            interaction = y[3]-y[2]-y[1]+y[0]
            np.testing.assert_array_equal(a+b,effect)
            pairs.append(np.stack([effect,a,b,interaction]).T)
            for j in range(len(day)):
                picked = int(selection[si,day[j],member[j]] == lag[j]-2)
                detail.append([source,ev,days[day[j]],member[j],lag[j],picked,*y[:,j],effect[j],a[j],b[j],interaction[j]])
        diff = pairs[1]-pairs[0]
        total,a,b,interaction = diff.T
        candidates = np.column_stack([total,a,b,abs(total),abs(a),abs(b),abs(b)-abs(a)])
        byday = np.zeros((len(days),candidates.shape[1]))
        np.add.at(byday,day,candidates/(5*9))
        rng = np.random.default_rng(0)
        draws = np.column_stack([rng.choice(g,(3000,len(g))) for k in np.unique(blocks)
                                 for g in [np.flatnonzero(blocks==k)]])
        ci = np.quantile(byday[draws].mean(1),[.025,.975],axis=0)
        metrics = ('total','command','do_path','abs_total','abs_command','abs_do_path','dominance')
        for j,metric in enumerate(metrics):
            summary.append([source,metric,byday[:,j].mean(),*ci[:,j],len(day),int((a*b<0).sum()),int((interaction!=0).sum())])
        for i,k in enumerate(days):
            dated.append([source,k,*byday[i]])
    for fname,rows,cols in [
        ('cases',detail,'source evaluator date member lag selected y00 y10 y01 y11 total command do_path interaction'),
        ('effects',summary,'source metric mean lo hi candidates opposing unequal_orders'),
        ('daily',dated,'source date total command do_path abs_total abs_command abs_do_path dominance')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{fname}.csv',index=False,mode='x')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=[*names,'report'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.mode=='report': report()
    else: run(args.mode,args.smoke)
