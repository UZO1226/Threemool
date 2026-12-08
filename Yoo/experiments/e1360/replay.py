"""Cross local and full airflow predictors for the second and third DO sensors."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
MODES = ('FF','LF','FL','LL')


def sensor_inputs(x,k):
    return x[:,[*range(14),14+k,19+k]]


def smoke():
    x = np.arange(48).reshape(2,24)
    np.testing.assert_equal(sensor_inputs(x,3)[:,-2:],x[:,[17,22]])
    np.testing.assert_equal(sensor_inputs(x,4)[:,-2:],x[:,[18,23]])
    np.testing.assert_equal(sensor_inputs(x,3)[:,:14],x[:,:14])


def rollout(bank,local,mode,cap,start,previous,exo,flow):
    state = start
    steps = []
    for h in range(4):
        air = flow[:,h]
        x = np.column_stack((state,exo[:,h],air/1000,previous/1000))
        delta = []
        for k,reg in enumerate(bank):
            if k>=3 and mode[k-3]=='L':
                delta.append(local[k-2].predict(sensor_inputs(x,k)))
            else:
                delta.append(reg.predict(x))
        state = np.clip(state+np.column_stack(delta),0,cap)
        steps.append(state)
        previous = air
    return np.stack(steps,axis=1)


def run(out):
    out.mkdir(exist_ok=False)
    raw = np.load(ROOT/'e1287/inputs.npz')
    idx = raw['days'].argsort()
    dates,s,q,e = [raw[k][idx] for k in ('days','state','zone','exo')]
    rows = []
    for f in range(3):
        bank,cap = joblib.load(ROOT/f'e1322/models{f}.joblib')
        local = joblib.load(ROOT/f'e1326/models{f}.joblib')['local']
        d,t = np.indices((9,84)).reshape(2,-1)
        d += 18+9*f
        t += 8
        ix = t[:,None]+np.arange(4)
        flows = q[d[:,None],ix]
        exo = e[d[:,None],ix]
        day_names = dates[d.reshape(9,84)[:,0]]
        actual = s[d[:,None],ix+1,2:].max(-1).reshape(9,84,4)>2
        old = np.load(ROOT/f'e1359/fold{f}.npz')
        np.testing.assert_equal(day_names,old['dates'])
        paths = []
        for mode in MODES:
            forecasts = [rollout(bank[1],local,mode,cap,s[d,t],q[d,t-1],exo,cmd)
                         for cmd in (flows,.98*flows)]
            p = np.stack(forecasts,axis=1).reshape(9,84,2,4,5).transpose(0,2,1,3,4)
            paths.append(p)
            if mode=='FF':
                np.testing.assert_equal(p,old['paths'][:,0,:2])
            for j,date in enumerate(day_names):
                l,r = p[j]
                a,b = l[...,2:].max(-1)>2,r[...,2:].max(-1)>2
                c,h = l[...,0]>4,r[...,0]>4
                du = b.astype(int)-a
                if mode=='FF':
                    if j==0:
                        ref = []
                    ref.append(du)
                values = {'do_min':15*du.sum()/84,'nh_min':15*(h.astype(int)-c).sum()/84,
                          'factual_do_error':(a!=actual[j]).mean(),'do_cut_only':(b&~a).sum(),
                          'do_log_only':(a&~b).sum(),'nh_cut_only':(h&~c).sum(),
                          'nh_log_only':(c&~h).sum(),'same_flip':((du!=0)&(du==ref[j])).sum()}
                rows.extend((f,date,mode,k,v) for k,v in values.items())
        np.savez_compressed(out/f'fold{f}.npz',dates=day_names,t=np.arange(8,92),
                            models=MODES,arms=['logged','reduced'],paths=np.stack(paths,axis=1))
    daily = pd.DataFrame(rows,columns='fold date model metric value'.split())
    daily.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    ix = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    results = []
    for metric in ('do_min','nh_min','factual_do_error'):
        w = daily[daily.metric==metric].pivot(index=['fold','date'],columns='model',values='value')
        if metric!='factual_do_error':
            w['interaction'] = w.LL-w.LF-w.FL+w.FF
        for model in w:
            v = w[model].values
            results.append((model,metric,v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])))
    tab = pd.DataFrame(results,columns='model metric mean lo hi'.split())
    tab.to_csv(out/'intervals.csv',index=False)
    print(tab.to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1360')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        run(args.out)
