"""Choose a single feasible timing at the source and replay its exact commands."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'e1287'))
from replay import Dynamics, models, root

out = Path(os.getenv('E1320_OUT', root/'e1320'))
sources = ('legacy','mapped')
labels = ('U','L',*map(str,range(4,13)))


def minutes(state):
    return 15*np.stack([(state[...,0]>4).sum(-1),
                        (state[...,2:].max(-1)>2).sum(-1)],axis=-1)


def choose(cost):
    base = cost[0]
    best = np.zeros(base.shape[:-1],dtype=int)
    d,m = np.indices(best.shape)
    for arm in range(2,len(labels)):
        nh,do = cost[arm].transpose(2,0,1)
        old_nh,old_do = cost[best,d,m].transpose(2,0,1)
        allowed = (nh<base[...,0]) & (do<=base[...,1])
        better = (nh<old_nh) | ((nh==old_nh) & (do<old_do))
        best[allowed & better] = arm
    tied = (cost==cost[best,d,m]).all(-1)
    tied[:2] = False
    tied[:,best==0] = False
    return best,tied


def select():
    picks,ties = [],[]
    for source in sources:
        with np.load(root/f'e1319/{source}.npz') as z:
            np.testing.assert_array_equal(z['arms'][:-1],labels)
            best,tied = choose(minutes(z['states'][:-1]))
            picks.append(best)
            ties.append(tied)
    with (out/'selection.npz').open('xb') as f:
        np.savez_compressed(f,chosen=picks,tied=ties,sources=sources)


def simulate(evaluator,smoke):
    take = slice(0,1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks,obs,exo,zone = [z[k][take] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1287/{evaluator}.npz') as z:
        factual = z['factual'][take]
    dyn = Dynamics(models[evaluator])
    _,d,m = np.indices((len(labels),len(days),5)).reshape(3,-1)
    paths = []
    for source in sources:
        with np.load(root/f'e1319/{source}.npz') as z:
            np.testing.assert_array_equal(z['days'][take],days)
            flows = z['flows'][:-1,take]
        cur,prev = obs[d,0],zone[d,0]
        state = np.empty_like(flows)
        for t in range(95):
            cmd = flows[:,:,:,t].reshape(-1,5)
            pred = dyn.step(cur,exo[d,t],cmd,prev,m)
            cur = np.maximum(0,obs[d,t+1]+(pred-factual[d,m,t]))
            state[:,:,:,t] = cur.reshape(len(labels),len(days),5,5)
            prev = cmd
        with np.load(root/f'e1319/{evaluator}.npz') as z:
            n = len(labels) if source==evaluator else 2
            np.testing.assert_array_equal(state[:n],z['states'][:n,take])
        paths.append(state)
    if not smoke:
        with (out/f'{evaluator}.npz').open('xb') as f:
            np.savez_compressed(f,states=paths,days=days,blocks=blocks,sources=sources,arms=labels)
    print(evaluator,len(days),'days checked',flush=True)


def report():
    selection = np.load(out/'selection.npz')
    daily,effects,events,volumes = [],[],[],[]
    for evaluator in sources:
        z = np.load(out/f'{evaluator}.npz')
        states,days,blocks = z['states'],z['days'],z['blocks']
        rng = np.random.default_rng(0)
        draw = np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks)
                                for g in [np.flatnonzero(blocks==b)]])
        for i,source in enumerate(sources):
            with np.load(root/f'e1319/{source}.npz') as src:
                air = .25*src['flows'][:-1].sum((-1,-2))
                opens = src['opening']
            cost = minutes(states[i])
            pick = selection['chosen'][i]
            tied = selection['tied'][i]
            d,m = np.indices(pick.shape)
            active = pick!=0
            fixed = np.where(active,2,0)
            names = ('S','F','U','L')
            indices = [pick,fixed,np.zeros_like(pick),np.ones_like(pick)]
            value = np.stack([cost[idx,d,m] for idx in indices])
            volume = np.stack([air[idx,d,m] for idx in indices])
            gap = 100*abs(volume[:2]/volume[2]-1).max()
            assert gap<=.01
            for a,name in enumerate(names):
                volumes.append([source,evaluator,name,volume[a].mean(),100*(1-volume[a].mean()/volume[3].mean()),100*abs(volume[a]/volume[2]-1).max()])
                for k,date in enumerate(days):
                    daily.append([source,evaluator,date,name,*value[a,k].mean(0),volume[a,k].mean()])
            for a,b in ((0,2),(0,1),(0,3),(1,2)):
                diff = (value[a]-value[b]).mean(1)
                ci = np.quantile(diff[draw].mean(1),[.025,.975],axis=0)
                for j,metric in enumerate(('nh4','max_do')):
                    effects.append([source,evaluator,names[a],names[b],metric,diff[:,j].mean(),*ci[:,j]])
            all_diff = cost-cost[0]
            good = (all_diff[...,0]<0)&(all_diff[...,1]<=0)
            for k,j in np.argwhere(active):
                eq = tied[:,k,j]
                matches = good[eq,k,j]
                dn,dd = all_diff[pick[k,j],k,j]
                events.append([source,evaluator,days[k],j,opens[k,j],labels[pick[k,j]],dn,dd,int(good[pick[k,j],k,j]),eq.sum(),int(matches.any()),int(matches.all())])
    for name,rows,cols in [
        ('daily',daily,'source evaluator date arm nh4 max_do air'),
        ('effects',effects,'source evaluator arm base metric delta lo hi'),
        ('volumes',volumes,'source evaluator arm mean_m3 saving_pct max_gap_u_pct'),
        ('selected',events,'source evaluator date member opening lag nh4_diff do_diff retained tied any_tied all_tied')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{name}.csv',index=False,mode='x')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['select',*sources,'report'])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.mode=='select': select()
    elif args.mode=='report': report()
    else: simulate(args.mode,args.smoke)
