"""Evaluate a fixed grid of four-step airflow commands from matched origins."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
GRID = (98,99,100,101,102)
MODES = ('FF','LL')


def air_pair(flow, day, t, step, scale):
    return flow[day,t+step]*scale, flow[day,t+step-1]*(scale if step else 1.)


def alarms(w):
    return np.stack([(w[...,2:]>2).any(-1), w[...,0]>4],axis=-1)


def paired_sensor(low,high):
    sensor = np.argmax(np.abs(low),axis=-1)[...,None]
    left = np.take_along_axis(low,sensor,axis=-1)[...,0]
    right = np.take_along_axis(high,sensor,axis=-1)[...,0]
    return np.sign(left)*np.sign(right)


def smoke():
    q = np.arange(6).reshape(1,6,1)
    assert air_pair(q,0,2,0,.5)==(1.,1.)
    assert air_pair(q,0,2,1,.5)==(1.5,1.)
    w = np.array([4.,0.,1.,2.,1.])
    np.testing.assert_equal(alarms(w),[False,False])
    np.testing.assert_equal(alarms(w+[0,0,1.1,-1,0]),[True,False])
    assert paired_sensor(np.array([1.,-1.,0]),np.array([-2.,-1.,0]))==-1


def evaluate(out):
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    days,s,e,q = [raw[key][order] for key in ('days','state','exo','zone')]
    out.mkdir(exist_ok=False)
    daily, mirrors = [], []
    for f in range(3):
        ref = np.load(ROOT/f'e1362/fold{f}.npz')
        prior = np.load(ROOT/f'e1363/fold{f}.npz')
        bank,cap = joblib.load(ROOT/f'e1322/models{f}.joblib')
        local = joblib.load(ROOT/f'e1326/models{f}.joblib')['local']
        d,t = np.indices((9,84)).reshape(2,-1)
        d += 18+9*f
        t += 8
        dates = days[d[::84]]
        np.testing.assert_equal(dates,ref['dates'])
        observed = s[d[:,None],t[:,None]+np.arange(1,5)].reshape(9,84,4,5)
        paths = []
        for m,mode in enumerate(MODES):
            bias = ref['bias'][m,1].reshape(-1)
            runs = []
            for percent in GRID:
                state = s[d,t]
                steps = []
                for h in range(4):
                    flow,previous = air_pair(q,d,t,h,percent/100)
                    x = np.column_stack((state,e[d,t+h],flow/1000,previous/1000))
                    dx = [tree.predict(x) for tree in bank[1][:3]]
                    for k in (3,4):
                        if mode=='FF':
                            dx.append(bank[1][k].predict(x))
                        else:
                            dx.append(local[k-2].predict(x[:,[*range(14),14+k,19+k]]))
                    state = state+np.column_stack(dx)
                    state[:,4] += bias
                    state = np.clip(state,0,cap)
                    steps.append(state)
                path = np.stack(steps,axis=1).reshape(9,84,4,5)
                if percent in (98,100):
                    np.testing.assert_equal(path,ref['paths'][m,1,:,int(percent==98)])
                runs.append(path)
            runs = np.stack(runs)
            paths.append(runs)
            delta = runs-runs[2]
            flags = alarms(observed+delta)
            flips = flags.astype(np.int8)-flags[2]
            np.testing.assert_equal(flips[0],prior['flips'][m,2,1])
            for k,label in enumerate(('DO','NH4')):
                for name,a in zip([str(v) for v in GRID]+['102-98'],
                                  [*flips[...,k],flips[4,...,k]-flips[0,...,k]]):
                    for j,date in enumerate(dates):
                        b = a[j]
                        daily.append((f,date,mode,label,name,15*b.sum()/84,(b>0).sum(),(b<0).sum()))
            signs = paired_sensor(delta[0,...,2:],delta[4,...,2:])
            for j,date in enumerate(dates):
                z = signs[j][flips[0,j,...,0]!=0]
                mirrors.append((f,date,mode,len(z),(z<0).sum(),(z>0).sum(),(z==0).sum()))
        np.savez_compressed(out/f'fold{f}.npz',dates=dates,t=np.arange(8,92),grid=GRID,modes=MODES,paths=paths)
    frame = pd.DataFrame(daily,columns='fold date mode target dose minutes added removed'.split())
    frame.to_csv(out/'daily.csv',index=False)
    pd.DataFrame(mirrors,columns='fold date mode flips opposite same zero'.split()).to_csv(out/'mirror.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    ix = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    records=[]
    for key,g in frame.groupby(['mode','target','dose']):
        v=g.sort_values(['fold','date']).minutes.to_numpy()
        records.append((*key,v.mean(),*np.quantile(v[ix].mean(1),[.025,.975]),g.added.sum(),g.removed.sum()))
    table=pd.DataFrame(records,columns='mode target dose mean lo hi added removed'.split())
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1364')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.smoke:
        smoke()
    else:
        evaluate(args.out)
