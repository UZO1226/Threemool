"""Test how carrying state and previous airflow changes two-hour replay."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
CONDITIONS = ('R', 'S', 'A', 'F')
ARMS = ('gate', 'logged')


def rollout(bank, upper, state, previous, env, air):
    states = []
    for i in range(air.shape[1]):
        x = features(state, env[:, i], air[:, i], previous)
        state = np.clip(state + np.column_stack([reg.predict(x) for reg in bank]), 0, upper)
        states.append(state)
        previous = air[:, i]
    return np.stack(states, axis=1)


def boundary(mode, observed, simulated, recorded_air, replay_air):
    return (simulated if mode in ('S', 'F') else observed,
            replay_air if mode in ('A', 'F') else recorded_air)


def smoke():
    assert [boundary(c, 1, 2, 3, 4) for c in CONDITIONS] == [(1,3),(2,3),(1,4),(2,4)]


def run(out):
    out.mkdir(exist_ok=False)
    with np.load(ROOT/'e1287/inputs.npz') as data:
        order = data['days'].argsort()
        days, state, exo, flow = [data[k][order] for k in ('days','state','exo','zone')]
    rows = []
    for fold in range(3):
        with np.load(ROOT/f'e1341/fold{fold}.npz') as src:
            idx = np.flatnonzero(src['u'] < 87)
            dates, u = src['dates'][idx], src['u'][idx]
            np.testing.assert_equal(dates, src['dates'][idx+1])
            np.testing.assert_equal(u+4, src['u'][idx+1])
            schedules = src['air'][[3,5]]
            air = np.concatenate((schedules[:,idx], schedules[:,idx+1]),axis=2)
        d = days.searchsorted(dates)
        env = exo[d[:,None],u[:,None]+np.arange(1,9)]
        bank, upper = joblib.load(ROOT/f'e1322/models{fold}.joblib')
        observed = state[d,u+9]
        paths = []
        for a, schedule in enumerate(air):
            first = rollout(bank[1],upper,state[d,u+1],flow[d,u],env[:,:4],schedule[:,:4])
            branches = []
            for mode in CONDITIONS:
                start, prev = boundary(mode,state[d,u+5],first[:,-1],flow[d,u+4],schedule[:,3])
                second = rollout(bank[1],upper,start,prev,env[:,4:],schedule[:,4:])
                branches.append(np.concatenate((first,second),axis=1))
                end_nh4, end_do = second[:,-1,0], second[:,-1,2:].max(-1)
                nh_error, do_error = end_nh4-observed[:,0], end_do-observed[:,2:].max(-1)
                metrics = np.column_stack((end_nh4,end_do,(second[...,0]>4).sum(1)*15,
                           (second[...,2:]>2).any(-1).sum(1)*15,schedule.sum((1,2))/4,
                           nh_error,abs(nh_error),do_error,abs(do_error)))
                for day in np.unique(dates):
                    rows.append((fold,day,ARMS[a],mode,*metrics[dates==day].mean(0)))
            paths.append(branches)
        np.savez_compressed(out/f'fold{fold}.npz',dates=dates,u=u,air=air,paths=np.array(paths),
                            observed=observed,modes=CONDITIONS,arms=ARMS)
    metrics = 'nh4 do_max nh4_min do_min volume nh_bias nh_mae do_bias do_mae'.split()
    daily = pd.DataFrame(rows,columns=['fold','date','arm','mode',*metrics])
    daily.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    indices = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    result = []
    for k,metric in enumerate(metrics):
        frame = daily.pivot(index=['fold','date'],columns=['mode','arm'],values=metric)
        values = {mode:frame[mode]['gate']-frame[mode]['logged'] if k < 5
                  else frame[mode]['logged'] for mode in CONDITIONS}
        values['F-R'] = values['F']-values['R']
        for mode, series in values.items():
            delta = series.to_numpy()
            lo,hi = np.quantile(delta[indices].mean(1),[.025,.975])
            result.append((metric,mode,delta.mean(),lo,hi))
    table = pd.DataFrame(result,columns='metric mode mean lo hi'.split())
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--out',type=Path,default=ROOT/'e1342')
    args = parser.parse_args()
    smoke() if args.smoke else run(args.out)
