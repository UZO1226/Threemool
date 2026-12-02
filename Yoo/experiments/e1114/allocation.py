"""NH4 value of allocating equal numbers of cuts at each decision stage."""
from itertools import combinations
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OUT = ROOT/'e1114'
FITS = (0,198,1,2,3,4,5,6)
HALVES = [(0,*three) for three in combinations(range(1,8),3)]
METHODS = ('random','nh4','nh4_H','nh4_F','nh4_tree','cross_fit','perfect')
BUDGETS = (.25,.50)


def lowest(scores, fraction):
    """Equal inclusion probabilities among ties at the selection boundary."""
    n = len(scores)
    quota = fraction*n
    kth = int(np.ceil(quota))-1
    boundary = np.partition(scores,kth,axis=0)[kth]
    below = scores < boundary
    ties = scores == boundary
    prob = below + ties*((quota-below.sum(0))/ties.sum(0))
    np.testing.assert_allclose(prob.sum(0),quota,atol=1e-10)
    return prob


def inputs(cond):
    with np.load(ROOT/f'e1107/{cond}.npz') as old:
        dates = old['day']
        h = old['state'][:,1:,0]
        original = (old['trace'][1:7]-old['trace'][-1]).mean(-1).T
    labels = []
    for fit in FITS:
        with np.load(ROOT/f'e1113/{cond}_{fit}.npz') as z:
            np.testing.assert_array_equal(z['day'],dates)
            value = z['daily'][:,1:]/5
            np.testing.assert_allclose(value,z['trace'][:,1:].mean(-1),atol=1e-12)
            labels.append(value)
    np.testing.assert_allclose(original,labels[0],atol=1e-10)
    signals=[]
    for seed in range(32):
        with np.load(ROOT/f'e1108/seed{seed}/prefix_head.npz') as z:
            assert z['steps'][-1]==2880
            head=z[cond][-1,:,1:,0]-z[cond][-1,:,1:,1]
        with np.load(ROOT/f'e1109/seed{seed}/feasibility.npz') as z:
            feas=z[cond][:,1:,0]-z[cond][:,1:,1]
        with np.load(ROOT/f'e1112/seed{seed}.npz') as z:
            tree=z['pred'][list(z['arms']).index('tree'),list(z['conditions']).index(cond),:,:,0]
        signals.append(np.stack([head,feas,tree],axis=-1))
    return dates,h,np.stack(signals,axis=2),np.stack(labels,axis=-1)


def measure(h,signals,y):
    # Select with four fits including 0. Score exclusively on the complementary four.
    select = np.stack([y[...,ix].mean(-1) for ix in HALVES],axis=-1)
    evaluate = np.stack([y[...,[i for i in range(8) if i not in ix]].mean(-1)
                         for ix in HALVES],axis=-1)
    h_rank = rankdata(h,axis=0)
    blend = h_rank[:,:,None,None]+rankdata(signals,axis=0)
    tail = lowest(-evaluate,.05)
    results = []
    for q in BUDGETS:
        base = lowest(h,q)[:,:,None]
        learned = lowest(blend,q)
        fixed = [np.full_like(base,q),base,*[learned[:,:,:,i] for i in range(3)]]
        # Separate averages across policy seeds and held-out fit halves.
        weights = [w.mean(axis=-1,keepdims=True) for w in fixed]
        weights.extend([lowest(select,q),lowest(evaluate,q)])
        def average(v):
            return v.sum(1).mean()
        results.append([[average(w*evaluate),average((base-w)*evaluate),
                         average((base-w)*evaluate*tail)] for w in weights])
        np.testing.assert_allclose(results[-1][0][0],6*q*y[:,:,1:].mean(),atol=1e-12)
        assert np.min(np.array(results[-1])[:,0]) >= results[-1][-1][0]-1e-12
    return np.array(results)


def run(cond):
    days,h,signals,y=inputs(cond)
    rng=np.random.default_rng(1114)
    blocks=((rng.integers(27,size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    draws=[]
    for dates in [np.arange(27),*blocks]:
        ix=(dates[:,None]*5+np.arange(5)).ravel()
        draws.append(measure(h[ix],signals[ix],y[ix]))
    OUT.mkdir(exist_ok=True)
    path=OUT/f'{cond}.part.npz'
    np.savez_compressed(path,values=draws,days=days,blocks=blocks,methods=METHODS,
                        budgets=BUDGETS,halves=HALVES,fits=FITS)
    path.replace(OUT/f'{cond}.npz')
    print(cond,'399 date blocks complete',flush=True)


def report():
    rows=[]
    for cond in ('held','dev_raw'):
        with np.load(OUT/f'{cond}.npz') as z:
            values=z['values']
        for i,q in enumerate(BUDGETS):
            for j,name in enumerate(METHODS):
                measures=values[:,i,j].T
                for label,v in zip(('daily','gain','tail','per_cut'),[*measures,measures[0]/(6*q)]):
                    rows.append((cond,q,name,label,v[0],*np.quantile(v[1:],[.025,.975])))
            diff=values[:,i,3,1]-values[:,i,2,1]
            rows.append((cond,q,'F_minus_H','gain',diff[0],*np.quantile(diff[1:],[.025,.975])))
    table=pd.DataFrame(rows,columns=['condition','budget','method','metric','point','day_lo','day_hi'])
    table.to_csv(HERE/'summary.csv',index=False)
    main=table.query("condition=='dev_raw' and metric=='gain'").set_index(['method','budget'])
    perfect=main.loc['perfect']
    cross=main.loc['cross_fit']
    transfer=bool(((cross.point>=.03)&(cross.day_lo>0)).all())
    candidates=[]
    for method in ('nh4_F','nh4_tree'):
        rule=main.loc[method]
        if transfer and ((rule.point>=.5*cross.point)&(rule.day_lo>0)).all():
            candidates.append(method)
    verdict=dict(small_additive_ceiling=bool((perfect.day_hi<.01).all()),
                 transfer_threshold_met=transfer,closed_loop_candidates=candidates)
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['held','dev_raw','report','smoke'])
    action=p.parse_args().action
    if action=='smoke':
        np.testing.assert_allclose(lowest(np.array([1.,1.,2.,3.]),.25),[.5,.5,0,0])
        _,h,x,y=inputs('held')
        v=measure(h[:10],x[:10],y[:10])
        assert v.shape==(2,7,3) and np.isfinite(v).all()
    elif action=='report':
        report()
    else:
        run(action)
