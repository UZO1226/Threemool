"""Refit the e1370 models on equally long recent training windows."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e35'))
from mapping import STATE, EXO, ZONES, monotone_constraints
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
KEYS = ['pair', 'cut_day', 'stable_day', 'slot']
TARGETS = {'DO3': 4, 'NH4': 0}


def fit_prior(days):
    table = pd.read_pickle(ROOT/'e139/main/prefix148/prepared/data.pkl')['data']
    inputs, changes, maxima = [], [], []
    for day in days:
        frame = table.loc[day]
        assert len(frame) == 96
        s, e, q = (frame[cols].to_numpy(float) for cols in (STATE, EXO, ZONES))
        inputs.append(features(s[:-1],e[:-1],q[:-1],np.vstack([q[:1],q[:-2]])))
        changes.append(np.diff(s,axis=0))
        maxima.append(s.max(0))
    x, y = np.vstack(inputs), np.vstack(changes)
    bank = []
    for j in range(5):
        model = HistGradientBoostingRegressor(max_iter=100, learning_rate=.08, max_leaf_nodes=15,
            min_samples_leaf=20, random_state=0, early_stopping=False, monotonic_cst=monotone_constraints(j))
        bank.append(model.fit(x,y[:,j]))
    return bank, np.maximum(1.,1.2*np.max(maxima,axis=0))


def path(bank, cap, initial, exo, air, previous):
    state = initial.copy()
    for h in range(4):
        current = air[:,h]
        x = features(state,exo[:,h],current,previous)
        state = np.clip(state + np.column_stack([model.predict(x) for model in bank]),0,cap)
        previous = current
    return state


def earlier_dates(allowed, first_day, count=68):
    previous = allowed[allowed < first_day]
    assert len(previous) >= count
    return previous[-count:]


def pair_scores(rows):
    arm = rows.copy()
    methods = ['old','recent','held','persist']
    for method in methods:
        arm[method] = (rows[method]-rows.observed).abs()
    keys = ['target','pair']
    level = arm.groupby(keys)[methods].mean().add_prefix('arm_')
    level['arm_recent-old'] = level.arm_recent-level.arm_old
    level['arm_recent-persist'] = level.arm_recent-level.arm_persist
    level['bias_recent'] = (rows.recent-rows.observed).groupby([rows[k] for k in keys]).mean()
    level['bias_old'] = (rows.old-rows.observed).groupby([rows[k] for k in keys]).mean()
    by_side = rows.groupby(keys+['side'])[['observed',*methods]].mean()
    difference = by_side.xs('cut',level='side')-by_side.xs('stable',level='side')
    for method in methods:
        level['pair_'+method] = (difference[method]-difference.observed).abs()
    level['pair_recent-held'] = level.pair_recent-level.pair_held
    return level


def smoke():
    assert earlier_dates(np.arange(10),7,3).tolist()==[4,5,6]
    rows=pd.DataFrame(dict(target='DO3',pair=1,side=['cut','stable','cut','stable'],
        observed=0.,old=0.,recent=[1.,0.,-1.,0.],held=0.,persist=0.))
    scores=pair_scores(rows).iloc[0]
    assert scores.arm_recent == .5 and scores.pair_recent==0.


def run(out):
    windows=pd.read_csv(ROOT/'e1294/windows.csv',usecols=KEYS)
    raw=np.load(ROOT/'e1287/inputs.npz')
    allowed=np.sort(np.load(ROOT/'e1260/locked.npz')['days'])
    assert len(set(allowed))==113 and len(windows)==20 and windows.pair.nunique()==15
    assert set(raw['days'])==set(allowed[68:])
    dates=pd.Index(raw['days'])
    old={side:np.load(ROOT/f'e1370/{side}.npz') for side in ('cut','stable')}
    out.mkdir(exist_ok=False)
    results, splits = [], []
    for pair,group in windows.groupby('pair'):
        first=min(group.cut_day.min(),group.stable_day.min())
        train=earlier_dates(allowed,first)
        bank,cap=fit_prior(train)
        joblib.dump((bank,cap),out/f'model{pair}.joblib')
        splits.extend((pair,first,d) for d in train)
        for side in old:
            ix=dates.get_indexer(group[side+'_day'])
            assert ix.min()>=0
            t=group.slot.to_numpy()
            z=old[side]
            q=raw['zone'][ix[:,None],t[:,None]+np.arange(4)]
            exo=raw['exo'][ix[:,None],t[:,None]+np.arange(4)]
            prev=raw['zone'][ix,t-1]
            start=raw['state'][ix,t]
            obs=raw['state'][ix,t+4]
            np.testing.assert_equal(start,z['initial'][group.index])
            np.testing.assert_equal(obs,z['observed'][group.index])
            pred=path(bank,cap,start,exo,q,prev)
            held=path(bank,cap,start,exo,np.repeat(prev[:,None],4,axis=1),prev)
            for name,j in TARGETS.items():
                results.append(group.assign(side=side,target=name,initial=start[:,j],observed=obs[:,j]-start[:,j],
                    old=z['factual'][group.index,j]-start[:,j],recent=pred[:,j]-start[:,j],
                    held=held[:,j]-start[:,j],persist=0.))
    pd.DataFrame(splits,columns=['pair','first_eval','train']).to_csv(out/'training.csv',index=False)
    arms=pd.concat(results,ignore_index=True)
    arms.to_csv(out/'arms.csv',index=False)
    pair=pair_scores(arms)
    pair.to_csv(out/'pairs.csv')
    draws=np.random.default_rng(0).integers(15,size=(3000,15))
    records=[]
    for target in TARGETS:
        for measure,series in pair.loc[target].items():
            values=series.to_numpy()
            lo,hi=np.quantile(values[draws].mean(1),[.025,.975])
            records.append((target,measure,values.mean(),lo,hi))
    report=pd.DataFrame(records,columns=['target','measure','mean','lo','hi'])
    report.to_csv(out/'intervals.csv',index=False)
    print(report.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1371')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
