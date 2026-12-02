"""Paired factorial contrasts of the FCSRL encoder gradient paths."""
import json
import numpy as np
import pandas as pd

from loss_paths import ARMS, CONDITIONS, HERE, OUT, PRIOR, SOURCE, STEPS
from evaluate_budget import correlations, TARGETS

CONTRASTS = ('F-H', 'B-D', 'D-H', 'B-F', 'B-H', 'interaction')
NAMES = (*ARMS, *CONTRASTS)


def data(condition):
    predictions = []
    for seed in range(32):
        arms = []
        for arm in ARMS:
            if arm in ('head', 'both'):
                name = 'prefix_head' if arm == 'head' else 'prefix_full'
                with np.load(PRIOR/f'seed{seed}/{name}.npz') as z:
                    assert z['steps'][-1] == STEPS
                    a = z[condition][-1]
            else:
                with np.load(OUT/f'seed{seed}/{arm}.npz') as z:
                    assert z['steps'].item() == STEPS
                    a = z[condition]
            arms.append(a[...,0]-a[...,1])
        predictions.append(arms)
    return np.asarray(predictions).transpose(2,3,0,1)


def estimates(predictions, truth, nh, indices):
    # First four entries are the e1108 per-arm correlations before its contrasts.
    arms = correlations(predictions, truth, nh, indices)[:, :4, :]
    h,d,f,b = np.moveaxis(arms, 1, 0)
    contrasts = np.stack((f-h, b-d, d-h, b-f, b-h, (b-d)-(f-h)),axis=1)
    return np.concatenate((arms, contrasts), axis=1)


def main():
    rng = np.random.default_rng(1109)
    draws = rng.integers(32,size=(10000,32))
    blocks = ((rng.integers(27,size=(399,7,1))+np.arange(4))%27).reshape(399,-1)[:,:27]
    rows, seed_rows = [], []
    for c in CONDITIONS:
        x = data(c)
        with np.load(SOURCE/f'{c}.npz') as z:
            truth = np.stack([z[k] for k in TARGETS],-1)
            nh = z['state'][...,0]
        a = estimates(x,truth,nh,np.arange(135))
        dates = np.stack([estimates(x,truth,nh,(5*d[:,None]+np.arange(5)).ravel()).mean(0)
                          for d in blocks])
        for i,name in enumerate(NAMES):
            for t,target in enumerate(TARGETS):
                base = dict(condition=c,target=target,arm=name)
                v = a[:,i,t]
                seed_lo,seed_hi = np.quantile(v[draws].mean(1),[.025,.975])
                day_lo,day_hi = np.quantile(dates[:,i,t],[.025,.975])
                rows.append(dict(**base,mean=v.mean(),positive=int((v>0).sum()),
                                 seed_lo=seed_lo,seed_hi=seed_hi,day_lo=day_lo,day_hi=day_hi))
                seed_rows.extend(dict(**base,seed=s,partial=w) for s,w in enumerate(v))
    table = pd.DataFrame(rows)
    counts = {k:int((table.loc[table.arm==k,'seed_lo']>0).sum()) for k in CONTRASTS}
    bd = table[table.arm=='B-D']
    zero = int(((bd.seed_lo<=0)&(bd.seed_hi>=0)).sum())
    verdict = dict(positive_counts=counts, both_minus_dyn_contains_zero=zero,
                   feasibility_contribution=counts['F-H']>=5 and counts['B-D']>=5,
                   dynamics_pattern=counts['D-H']>=5 and zero>=4,
                   joint_dependence=max(counts['D-H'],counts['F-H'])<=1 and
                                   min(counts['B-H'],counts['interaction'])>=5)
    table.to_csv(HERE/'summary.csv',index=False)
    pd.DataFrame(seed_rows).to_csv(HERE/'seeds.csv',index=False)
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict, flush=True)


if __name__ == '__main__':
    main()
