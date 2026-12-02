"""Paired seed and calendar-block estimates for the three prespecified budgets."""
import json

import numpy as np
import pandas as pd

from train_duration import ARMS, CHECKPOINTS, CONDITIONS, HERE, OUT, SOURCE
from evaluate_budget import correlations, TARGETS

# Flatten in temporal order, head first then feasibility encoder at each time.
LEVELS = tuple(f'{arm}_{n}' for n in CHECKPOINTS for arm in ARMS)
PAIRS = {
    **{f'encoder_gain_{n}': (f'feasibility_{n}', f'head_{n}') for n in CHECKPOINTS},
    **{f'{arm}_change_{n}': (f'{arm}_{n}', f'{arm}_2880')
       for arm in ARMS for n in CHECKPOINTS[1:]},
}
NAMES = (*LEVELS,*PAIRS)


def read_scores(c):
    rows = []
    for seed in range(32):
        arms = []
        for arm in ARMS:
            with np.load(OUT/f'seed{seed}/{arm}.npz') as z:
                np.testing.assert_array_equal(z['steps'], CHECKPOINTS)
                a = z[c]
            arms.append(a[...,0]-a[...,1])
        rows.append(arms)
    x = np.array(rows).transpose(3,4,0,2,1)
    return x.reshape(*x.shape[:3],len(LEVELS))


def estimate(x,y,h,ix):
    vals = correlations(x,y,h,ix)[:,:len(LEVELS),:]
    pairs = [vals[:,LEVELS.index(a)]-vals[:,LEVELS.index(b)] for a,b in PAIRS.values()]
    return np.concatenate((vals,np.stack(pairs,1)),axis=1)


def main():
    rng = np.random.default_rng(1111)
    draws = rng.integers(32,size=(10000,32))
    blocks = ((rng.integers(27,size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    rows, seed_rows, all_scores, all_dates = [], [], [], []
    for c in CONDITIONS:
        with np.load(SOURCE/f'{c}.npz') as z:
            y,h = np.stack([z[k] for k in TARGETS],-1),z['state'][...,0]
        x = read_scores(c)
        scores = estimate(x,y,h,np.arange(135))
        dates = np.stack([estimate(x,y,h,(5*b[:,None]+np.arange(5)).ravel()).mean(0) for b in blocks])
        all_scores.append(scores)
        all_dates.append(dates)
        for i,name in enumerate(NAMES):
            for j,target in enumerate(TARGETS):
                v = scores[:,i,j]
                base = dict(condition=c,target=target,metric=name)
                slo,shi = np.quantile(v[draws].mean(1),[.025,.975])
                dlo,dhi = np.quantile(dates[:,i,j],[.025,.975])
                rows.append(dict(**base,mean=v.mean(),positive=int((v>0).sum()),
                                 seed_lo=slo,seed_hi=shi,day_lo=dlo,day_hi=dhi))
                seed_rows.extend(dict(**base,seed=n,partial=w) for n,w in enumerate(v))
    periods = []
    for name,ix in [('earlier',[0]),('later',[1,2])]:
        # The two later fits share dates, so align their resampled blocks.
        i = NAMES.index('feasibility_change_11520')
        v = np.array(all_scores)[ix,:,i,:].mean(axis=(0,2))
        d = np.array(all_dates)[ix,:,i,:].mean(axis=(0,2))
        slo,shi = np.quantile(v[draws].mean(1),[.025,.975])
        dlo,dhi = np.quantile(d,[.025,.975])
        periods.append(dict(period=name,mean=v.mean(),positive=int((v>0).sum()),
                            seed_lo=slo,seed_hi=shi,day_lo=dlo,day_hi=dhi))
    loss_rows = []
    for seed in range(32):
        for arm in ARMS:
            with np.load(OUT/f'seed{seed}/{arm}.npz') as z:
                for n in CHECKPOINTS:
                    loss_rows.append(dict(seed=seed,arm=arm,step=n,mean_last50=z['losses'][n-50:n].mean()))
    losses = pd.DataFrame(loss_rows)
    means = losses[losses.arm=='feasibility'].groupby('step').mean_last50.mean()
    table = pd.DataFrame(rows)
    late = table.query("metric=='feasibility_11520' and condition!='held'")
    daily = late[late.target=='daily']
    assert len(daily)==2 and len(late)==4
    eligible = int(((daily['mean']>=.10)&(daily.day_lo>0)).sum())
    gain = int((table.query("metric=='encoder_gain_11520'").seed_lo>0).sum())
    verdict = dict(eligible_late_daily=eligible,policy_candidate=eligible==2,
                   below_threshold_late=int((late['mean']<.10).sum()), encoder_gain_cells=gain,
                   late_degradation=bool(means[11520]<means[2880] and periods[1]['seed_hi']<0))
    table.to_csv(HERE/'summary.csv',index=False)
    pd.DataFrame(seed_rows).to_csv(HERE/'seeds.csv',index=False)
    pd.DataFrame(periods).to_csv(HERE/'periods.csv',index=False)
    losses.to_csv(HERE/'losses.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict,flush=True)


if __name__=='__main__':
    main()
