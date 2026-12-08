"""Cross logged-command delay with uniform airflow reduction on fixed replay windows."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
ARMS = ('L', 'D', 'H', 'L2', 'D2', 'H2')
METRICS = ('volume', 'nh_minutes', 'do_minutes', 'terminal_nh')
PAIRS = [('D2','L'), ('D','H'), ('D','L'), ('H','L'), ('D2','D'),
         ('H2','H'), ('L2','L'), ('D2','L2')]


def schedules(flow, times):
    ix = times[:, None] + np.arange(4)
    current = flow[ix]
    delayed = flow[ix-1]
    held = np.repeat(delayed[:, :1], 4, axis=1)
    base = np.stack((current, delayed, held))
    return np.concatenate((base, .98*base))


def smoke():
    flow = np.repeat(np.arange(9.)[:, None], 5, axis=1)
    a = schedules(flow, np.array([2]))
    np.testing.assert_equal(a[:3, 0, :, 0], [[2,3,4,5],[1,2,3,4],[1,1,1,1]])
    np.testing.assert_equal(a[3:], .98*a[:3])


def simulate(initial, previous, exo, schedules, bank, upper, masked):
    # Each model sees the same four schedules and its own predicted state.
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
    days, state, exo, flow = [raw[k][order] for k in ('days','state','exo','zone')]
    times = np.arange(8,92)
    ix = times[:,None]+np.arange(4)

    # Check the energy proxy using commands alone before opening water-model files.
    volumes = []
    for q in flow[18:45]:
        a = schedules(q,times)
        v = a.sum((2,3))/4
        np.testing.assert_allclose(v[3:], .98*v[:3])
        np.testing.assert_allclose(v[1]-v[0], (q[times-1]-q[times+3]).sum(1)/4, atol=1e-10)
        volumes.append(v.mean(1))
    print('Command-only mean D2 minus 0.99L (Nm3)', np.mean([v[4]-.99*v[0] for v in volumes]),flush=True)

    rows = []
    for f in range(3):
        banks, cap = joblib.load(ROOT/f'e1322/models{f}.joblib')
        masked = joblib.load(ROOT/f'e1352/model{f}.joblib')
        old = np.load(ROOT/f'e1355/fold{f}.npz')
        baseline = old['paths']
        paths, commands = [], []
        for j,date in enumerate(old['dates']):
            day = 18+9*f+j
            assert date == days[day]
            a = schedules(flow[day],times)
            water = np.stack([simulate(state[day,times],flow[day,times-1],exo[day,ix],
                                       a,banks[1],cap,m) for m in (None,masked)])
            np.testing.assert_equal(water[:,[0,2]], baseline[j,:,:2])
            np.testing.assert_equal(water[:,1,:,0], water[:,2,:,0])
            np.testing.assert_equal(water[:,4,:,0], water[:,5,:,0])
            paths.append(water)
            commands.append(a)
            for m,model in enumerate(('N','M')):
                p = water[m]
                values = (a.sum((2,3))/4, 15*(p[...,0]>4).sum(-1),
                          15*(p[...,2:].max(-1)>2).sum(-1), p[:,:,-1,0])
                for metric, values_by_arm in zip(METRICS,values):
                    for i,arm in enumerate(ARMS):
                        rows.append((f,date,model,metric,arm,values_by_arm[i].mean()))
                    l,d,h = values_by_arm[:3]
                    rows.append((f,date,model,metric,'distance', (abs(d-l)-abs(h-l)).mean()))
        np.savez_compressed(out/f'fold{f}.npz',dates=old['dates'],t=times,arms=ARMS,
                            models=['N','M'],paths=paths,air=commands)
    df = pd.DataFrame(rows,columns='fold date model metric arm value'.split())
    df.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    idx = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows = []
    for (model,metric), group in df.groupby(['model','metric']):
        w = group.pivot(index=['fold','date'],columns='arm',values='value')
        terms = {a+'-'+b:w[a]-w[b] for a,b in PAIRS}
        terms['distance'] = w.distance
        if metric=='volume':
            terms['D2-0.99L'] = w.D2-.99*w.L
        for contrast,series in terms.items():
            v = series.to_numpy()
            rows.append((model,metric,contrast,v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])))
    tab = pd.DataFrame(rows,columns='model metric contrast mean lo hi'.split())
    tab.to_csv(out/'intervals.csv',index=False)
    print(tab[tab.contrast.isin(['D2-0.99L','D2-L','distance'])].to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1356')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        run(args.out)
