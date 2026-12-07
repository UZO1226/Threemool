"""Paired comparisons against measured threshold events on the same target slots."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

out = Path(os.environ.get('E1281_OUT','/home/jio/fcsrl_src/results/e1281'))


def events(x):
    return np.stack([x[...,0]>4,(x[...,2:]>2).any(-1)],-1)


def samples(days, blocks):
    rng = np.random.default_rng(0)
    strata = [np.flatnonzero(blocks==k) for k in np.unique(blocks)]
    stratified = np.column_stack([rng.choice(s,(3000,len(s))) for s in strata])
    indices = np.lib.stride_tricks.sliding_window_view(np.arange(len(days)),4)
    allowed = indices[(np.diff(days.astype('datetime64[D]')[indices],axis=1)==np.timedelta64(1,'D')).all(1)]
    moving = allowed[np.random.default_rng(0).integers(len(allowed),size=(3000,8))].reshape(3000,-1)[:,:len(days)]
    return dict(stratified=stratified, four_days=moving)


def main():
    with np.load(out/'forecasts.npz') as z:
        x,s,days,blocks = z['truth'],z['starts'],z['days'],z['blocks']
        ps = dict(zip(z['arms'],events(z['paths']).mean(3)))
    target = x[:,s[:,None]+np.arange(1,13)]
    y = events(target)
    now = x[:,s,None]
    ps['H'] = events(np.broadcast_to(now,target.shape)).astype(float)
    ps['T'] = events(now+(now-x[:,s-1,None])*np.arange(1,13)[:,None]).astype(float)
    ps['Z'] = np.zeros_like(ps['P'])
    rows, effects, daily = [], [], []
    scores = {}
    for arm,p in ps.items():
        assert p.shape==(29,6,12,2)
        scores[arm] = ((p-y)**2).mean((1,2))
        for k,n in enumerate(['NH4','DO']):
            v,label = p[...,k],y[...,k]
            tp = ((v>=.5)&label).sum()
            alarms = (v>=.5).sum()
            rows.append(dict(arm=arm,endpoint=n,brier=scores[arm][:,k].mean(),actual=label.sum(),
                             positive_days=label.any((1,2)).sum(),hits=tp,alarms=alarms,
                             recall=tp/label.sum(),precision=tp/alarms if alarms else np.nan))
            for d,score in zip(days,scores[arm][:,k]):
                daily.append(dict(date=d,arm=arm,endpoint=n,brier=score))
    draws = samples(days,blocks)
    passed = []
    for a,b in [('P','H'),('P','T'),('air','P'),('both','exo'),('exo','P'),('both','air'),('both','P')]:
        diff = scores[a]-scores[b]
        for k,n in enumerate(['NH4','DO']):
            row = dict(contrast=a+'-'+b,endpoint=n,mean=diff[:,k].mean())
            for name,ix in draws.items():
                row[name+'_low'],row[name+'_high'] = np.quantile(diff[:,k][ix].mean(1),[.025,.975])
            if a=='P':
                passed.append(bool(row['stratified_high']<0))
            effects.append(row)
    for name,values in [('scores',rows),('effects',effects),('daily',daily)]:
        pd.DataFrame(values).to_csv(out/(name+'.csv'),index=False,mode='x')
    (out/'gate.json').write_text(json.dumps(dict(comparisons=passed,passed=all(passed)),indent=2)+'\n')


if __name__=='__main__':
    main()
