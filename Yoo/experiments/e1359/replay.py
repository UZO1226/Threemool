"""Compare sustained airflow reduction with a factual-state reset for each DO1 tree."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
ARMS = ('F','A','B','C')
DROP = {'F': [], 'A':[14,19], 'B':[16,21], 'C':[14,16,19,21]}


def rollout(start, previous, exo, flows, update):
    # All windows in a fold are batched. L, R and X use the same origin.
    baseline = start
    reduced = start
    prev_l = prev_r = previous
    paths = []
    for h in range(4):
        flow = flows[:,h]
        cut = .98*flow
        x = update(baseline,exo[:,h],cut,prev_r)
        reduced = update(reduced,exo[:,h],cut,prev_r)
        baseline = update(baseline,exo[:,h],flow,prev_l)
        paths.append(np.stack((baseline,reduced,x)))
        prev_l,prev_r = flow,cut
    return np.stack(paths,axis=2)


def smoke():
    def update(st,exo,q,prev):
        return st + q + prev
    p = rollout(np.zeros((1,1)),np.array([[5.]]),np.zeros((1,4,1)),
                np.array([[[10.],[20.],[30.],[40.]]]),update)
    np.testing.assert_allclose(p[:,0,:2,0],[[15,45],[14.8,44.2],[14.8,44.4]])


def run(out):
    out.mkdir(exist_ok=False)
    data = np.load(ROOT/'e1287/inputs.npz')
    idx = data['days'].argsort()
    days,s,e,q = [data[k][idx] for k in ('days','state','exo','zone')]
    rows = []
    for f in range(3):
        d,t = np.indices((9,84)).reshape(2,-1)
        d += 18+9*f
        t += 8
        times = t[:,None]+np.arange(4)
        dates = days[d.reshape(9,84)[:,0]]
        banks,cap = joblib.load(ROOT/f'e1322/models{f}.joblib')
        fitted = joblib.load(ROOT/f'e1358/models{f}.joblib')
        old = np.load(ROOT/f'e1358/fold{f}.npz')
        frozen = np.load(ROOT/f'e1356/fold{f}.npz')
        np.testing.assert_equal(dates,old['dates'])
        np.testing.assert_equal(dates,frozen['dates'])
        records = []
        for arm in ARMS:
            def update(st,exo,current,prev):
                features = np.column_stack((st,exo,current/1000,prev/1000))
                delta = [tree.predict(features) if k!=2 else
                         fitted[arm].predict(np.delete(features,DROP[arm],axis=1))
                         for k,tree in enumerate(banks[1])]
                return np.clip(st+np.column_stack(delta),0,cap)

            p = rollout(s[d,t],q[d,t-1],e[d[:,None],times],q[d[:,None],times],update)
            p = p.reshape(3,9,84,4,5).transpose(1,0,2,3,4)
            records.append(p)
            np.testing.assert_equal(p[:,1,:,0],p[:,2,:,0])
            np.testing.assert_equal(p[:,0,:,0,2],old[arm])
            if arm=='F':
                frozen_paths = frozen['paths']
                np.testing.assert_equal(p[:,0],frozen_paths[:,0,0])
                np.testing.assert_equal(p[:,1],frozen_paths[:,0,3])
            for j,(date,paths) in enumerate(zip(dates,p)):
                l,r,x = paths
                y = s[d.reshape(9,84)[j],t.reshape(9,84)[j]+4,2]
                start = s[d.reshape(9,84)[j],t.reshape(9,84)[j],2]
                do = 15*(paths[:,:,:,2:].max(-1)>2).sum(-1)
                nh = 15*(paths[:,:,:,0]>4).sum(-1)
                measures = {'d15':r[:,0,2]-l[:,0,2], 'd60':r[:,-1,2]-l[:,-1,2],
                            'reset60':x[:,-1,2]-l[:,-1,2], 'state60':r[:,-1,2]-x[:,-1,2],
                            'do_min':do[1]-do[0], 'nh_min':nh[1]-nh[0],
                            'mae':abs(l[:,-1,2]-y),'persist_mae':abs(start-y)}
                rows.extend((f,date,arm,key,value.mean()) for key,value in measures.items())
        np.savez_compressed(out/f'fold{f}.npz',paths=np.stack(records,axis=1),dates=dates,
                            times=np.arange(8,92),models=ARMS,paths_order=['L','R','X'])
    df = pd.DataFrame(rows,columns='fold date model metric mean'.split())
    df.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    ix = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    results = []
    for keys,part in df.groupby(['model','metric']):
        v = part.sort_values(['fold','date'])['mean'].values
        results.append((*keys,v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])))
    tab = pd.DataFrame(results,columns=['model','metric','mean','lo','hi'])
    tab.to_csv(out/'intervals.csv',index=False)
    print(tab.to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1359')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        run(args.out)
