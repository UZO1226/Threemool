"""Calibrate the size of the frozen DO3 increment on two earlier days."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
ARMS = ('H', 'M', 'G', 'D')
QUALITY = ('reset_do3_mae', 'path_do3_mae', 'max_mae', 'nh4_mae')
OUTCOMES = ('volume', 'terminal_nh4', 'nh4_minutes', 'do_minutes')


def gain(x, y):
    nonzero = x != 0
    if not nonzero.any():
        return 0.
    ratio = y[nonzero] / x[nonzero]
    order = np.argsort(ratio)
    weight = abs(x[nonzero][order]).cumsum()
    return np.clip(ratio[order[weight.searchsorted(weight[-1]/2)]], 0., 1.)


def smoke():
    np.testing.assert_equal(gain(np.array([0., 0.]), np.ones(2)), 0.)
    for y, expected in [([0., 1.], 0.), ([2., 4.], 1.), ([-1., -2.], 0.),
                        ([0., .8], .4)]:
        x = np.array([1., 1.]) if y == [0., 1.] else np.array([1., 2.])
        np.testing.assert_equal(gain(x, np.array(y)), expected)
    sample = np.arange(190).reshape(2,95)
    np.testing.assert_equal(np.roll(sample,47,axis=1)[:,0], sample[:,48])


def inputs(state, exo, air, prior):
    return np.concatenate((state, exo, air/1000, prior/1000), axis=-1)


def masked_change(model, features):
    x = features.reshape(-1,24).copy()
    x[:,4] = 0
    return model.predict(x).reshape(features.shape[:-1])


def run(out):
    out.mkdir(exist_ok=False)
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    days, s, e, q = [raw[k][order] for k in ('days','state','exo','zone')]
    rows = []
    for f in range(3):
        ref = np.load(ROOT/f'e1347/fold{f}.npz')
        frozen = np.load(ROOT/f'e1352/fold{f}.npz')
        model = joblib.load(ROOT/f'e1352/model{f}.joblib')
        banks, upper = joblib.load(ROOT/f'e1322/models{f}.joblib')
        dates, u = ref['dates'], ref['u']
        d = days.searchsorted(dates)
        test = np.unique(d)
        cal = test[:,None] - [2,1]
        assert (days[cal] > max(frozen['train'])).all()
        prior = np.concatenate([q[cal][:,:,:1], q[cal][:,:,:-2]], axis=2)
        cx = inputs(s[cal][:,:,:-1], e[cal][:,:,:-1], q[cal][:,:,:-1], prior)
        dx = masked_change(model,cx)
        dy = np.diff(s[cal][...,4],axis=2)
        gains = np.array([[0., 1., gain(x,y), gain(x,np.roll(y,47,axis=1))] for x,y in zip(dx,dy)])
        t = u[:,None] + np.arange(1,9)
        ix = d[:,None]
        obs = s[ix,t+1]
        change = masked_change(model,inputs(s[ix,t], e[ix,t], q[ix,t], q[ix,t-1]))
        coefficients = gains[np.searchsorted(test,d)]
        saved=[]; resets=[]; clips=[]
        for ai, (policy, idx) in enumerate([('L',4),('F',0)]):
            air = ref['air'][idx]
            if ai == 0:
                np.testing.assert_equal(air,q[ix,t])
            arm_paths=[]; arm_clips=[]
            for j, arm in enumerate(ARMS):
                k = coefficients[:,j]
                current = s[d,u+1]
                last = q[d,u]
                path=[]; clipped=[]
                for h in range(8):
                    x = inputs(current,e[d,t[:,h]],air[:,h],last)
                    increments = [m.predict(x) for m in banks[1][:4]]
                    increments.append(k*masked_change(model,x))
                    raw_state = current+np.column_stack(increments)
                    clipped.append(np.sign(raw_state[:,4]-raw_state[:,4].clip(0,upper[4])).astype('int8'))
                    current = raw_state.clip(0,upper)
                    path.append(current)
                    last = air[:,h]
                p = np.stack(path,axis=1)
                arm_paths.append(p)
                arm_clips.append(np.stack(clipped,axis=1))
                if j < 2:
                    np.testing.assert_equal(p,frozen['paths'][ai,2-j])
                maximum = p[...,2:].max(-1)
                actual = obs[...,2:].max(-1)
                nh4 = p[...,0]
                if ai == 0:
                    reset = (s[ix,t,4]+k[:,None]*change).clip(0,upper[4])
                    resets.append(reset)
                for day in test:
                    b = d==day
                    if ai == 0:
                        quality = [abs(reset[b]-obs[b,:,4]).mean(),abs(p[b,:,4]-obs[b,:,4]).mean(),
                                   abs(maximum[b]-actual[b]).mean(),abs(nh4[b]-obs[b,:,0]).mean()]
                        alarm = maximum[b]>2
                        truth = actual[b]>2
                        counts = [(alarm & truth).sum(), (alarm & ~truth).sum(), (~alarm & truth).sum()]
                    else:
                        quality, counts = [np.nan]*4, [np.nan]*3
                    outcomes = [air[b].sum()/80, nh4[b,-1].mean(), (nh4[b]>4).sum()*.75,
                                (maximum[b]>2).sum()*.75]
                    rows.append((f,days[day],policy+arm,*quality,*outcomes,*counts))
            saved.append(arm_paths)
            clips.append(arm_clips)
        np.savez_compressed(out/f'fold{f}.npz', paths=saved, clipped=clips, reset=resets,
                            gains=gains,cal_dates=days[cal],dates=dates,u=u,arms=ARMS,policies=['L','F'])
    df = pd.DataFrame(rows,columns=['fold','date','arm',*QUALITY,*OUTCOMES,'tp','fp','fn'])
    df.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    ids = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows = []
    for metric in QUALITY+OUTCOMES:
        wide = df.pivot(index=['fold','date'],columns='arm',values=metric)
        pairs = [('LG','L'+a) for a in ('H','D','M')] if metric in QUALITY else [('F'+a,'L'+a) for a in ARMS]
        for left,right in pairs:
            v=(wide[left]-wide[right]).values
            rows.append((metric,left,right,v.mean(),*np.quantile(v[ids].mean(1),[.025,.975])))
    tab = pd.DataFrame(rows,columns=['metric','left','right','mean','lo','hi'])
    tab.to_csv(out/'intervals.csv',index=False)
    print(tab.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1353')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    smoke() if args.smoke else run(args.out)
