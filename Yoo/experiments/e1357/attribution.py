"""Evaluate all fixed zone reductions and attribute the model responses."""
import argparse
from math import comb
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
ZONES = 5
MASKS = np.arange(2**ZONES)
ACTIVE = (MASKS[:, None] & (1 << np.arange(ZONES))) != 0
TOL = 1e-12


def contributions(predictions):
    parts = []
    for zone in range(ZONES):
        without = MASKS[~ACTIVE[:,zone]]
        weights = [1/(ZONES*comb(ZONES-1,int(s).bit_count())) for s in without]
        change = predictions[without | (1 << zone)]-predictions[without]
        parts.append(np.tensordot(weights,change,axes=1))
    return np.stack(parts)


def smoke():
    a,b,c = ACTIVE.T[:3].astype(float)
    values = 2*a + b + 4*a*c
    np.testing.assert_allclose(contributions(values), [4,1,2,0,0],atol=TOL)


def simulate(initial, previous, exo, schedules, bank, upper, masked):
    # Each model sees the same schedules and its own predicted state.
    n = len(initial)
    cur = np.tile(initial,(len(schedules),1))
    prev = np.tile(previous,(len(schedules),1))
    steps = []
    for h in range(4):
        air = schedules[:,:,h].reshape(-1,5)
        x = np.column_stack((cur,np.tile(exo[:,h],(len(schedules),1)),air/1000,prev/1000))
        inc = [m.predict(x) for m in bank[:4]]
        if masked is None:
            inc.append(bank[4].predict(x))
        else:
            x[:,4] = 0.
            inc.append(masked.predict(x))
        cur = np.clip(cur+np.stack(inc,axis=1),0,upper)
        steps.append(cur.reshape(len(schedules),n,5))
        prev = air
    return np.stack(steps,axis=2)


def run(out):
    out.mkdir(exist_ok=False)
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    dates,states,exogenous,flows = [raw[k][order] for k in ('days','state','exo','zone')]
    t = np.arange(8,92)
    ix = t[:,None]+np.arange(4)
    rows = []
    for f in range(3):
        banks,upper = joblib.load(ROOT/f'e1322/models{f}.joblib')
        masked = joblib.load(ROOT/f'e1352/model{f}.joblib')
        reference = np.load(ROOT/f'e1356/fold{f}.npz')
        reference_paths = reference['paths']
        paths,shapley = [],[]
        for j,date in enumerate(reference['dates']):
            day = 18+9*f+j
            assert dates[day]==date
            flow = flows[day,ix][None]*np.where(ACTIVE,.98,1.)[:,None,None,:]
            outcomes = np.stack([simulate(states[day,t],flows[day,t-1],exogenous[day,ix],
                                          flow,banks[1],upper,m) for m in (None,masked)])
            np.testing.assert_equal(outcomes[:,[0,31]],reference_paths[j][:,[0,3]])
            phi = np.stack([contributions(y) for y in outcomes])
            np.testing.assert_allclose(phi.sum(1),outcomes[:,31]-outcomes[:,0],atol=TOL,rtol=0)
            paths.append(outcomes)
            shapley.append(phi)
            for m,model in enumerate(('N','M')):
                for k,sensor in enumerate(('DO1','DO2','DO3'),start=2):
                    related = phi[m,k,:,:,k]
                    rest = np.delete(phi[m,:,:,:,k],k,axis=0).sum(0)
                    alone = outcomes[m,1<<k,:,:,k]-outcomes[m,0,:,:,k]
                    total = outcomes[m,31,:,:,k]-outcomes[m,0,:,:,k]
                    for h in (0,3):
                        a,b = related[:,h],rest[:,h]
                        up = total[:,h]>TOL
                        rows.append((f,date,model,sensor,(h+1)*15,(abs(b)-abs(a)).mean(),
                                     abs(a).mean(),abs(b).mean(),up.sum(),
                                     (up & (a>TOL)).sum(),(up & (alone[:,h]>TOL)).sum(),
                                     (a>TOL).sum(),(alone[:,h]>TOL).sum()))
        np.savez_compressed(out/f'fold{f}.npz',t=t,dates=reference['dates'],masks=MASKS,
                            models=['N','M'],paths=paths,phi=shapley)
    df = pd.DataFrame(rows,columns=('fold date model sensor minute gap abs_mapped abs_other '
                                     'up up_mapped up_alone mapped_positive alone_positive').split())
    df.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    idx = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    results = []
    for keys,frame in df.groupby(['model','sensor','minute']):
        v = frame.sort_values(['fold','date']).gap.to_numpy()
        results.append((*keys,v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])))
    summary = pd.DataFrame(results,columns='model sensor minute mean lo hi'.split())
    summary.to_csv(out/'intervals.csv',index=False)
    print(summary.to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1357')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        run(args.out)
