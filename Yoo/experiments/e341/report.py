"""Aggregate paired seeds and separately measure input and action changes."""
from pathlib import Path
import numpy as np
import pandas as pd
from probe import OUT, HERE, COLUMNS, evaluation, T

names = T.rules.COLS

def summarize():
    rows, tails = [], []
    for seed in range(16):
        fitted = None
        for world in ['raw','refit']:
            with np.load(OUT / f'seed{seed}/{world}.npz') as z:
                assert list(z['arm']) == list(COLUMNS)
                assert z['inputs'].shape == (8,4,7,170,13)
                assert len(set(z['train_day'])) == 81
                assert set(z['train_day']).isdisjoint(z['day'])
                q = np.quantile(z['train_obs'].reshape(-1,13), [.01,.99], axis=0).astype('float32')
                np.testing.assert_array_equal(q,z['bounds'])
                if fitted is not None:
                    np.testing.assert_array_equal(q,fitted)
                fitted=q
                actual = z['actions']
                unchanged = z['original']
                ref = np.stack([evaluation.reference('dev_'+world,d,z['day'][::5])[0]
                                for d in evaluation.DRAWS])
                metrics = z['metrics']
                rel = T.rules.relative(metrics,ref[:,None]).mean((0,2))
                outside = (z['inputs']<q[0]) | (z['inputs']>q[1])
                for col,fraction in enumerate(outside[:,0].mean((0,1,2))):
                    tails.append(dict(seed=seed,world=world,col=col,outside_pct=100*fraction))
                for i,(arm,cols) in enumerate(COLUMNS.items()):
                    mask=outside[:,i][:,:,:,list(cols)].any(-1)
                    changes=actual[:,i]!=unchanged[:,i]
                    assert not (changes & ~mask).any()
                    rows.append(dict(seed=seed,world=world,arm=arm,**dict(zip(names,rel[i])),
                                     passed=T.rules.physical(rel[i]),outside_pct=100*mask.mean(),
                                     do_tail_pct=100*outside[:,i,:,:,2:5].any(-1).mean(),
                                     changed_pct=100*changes.mean(),
                                     path_changed_pct=100*(actual[:,i]!=actual[:,0]).mean()))
    tab=pd.DataFrame(rows)
    assert len(tab)==128
    tab.to_csv(HERE/'scores.csv',index=False)
    pd.DataFrame(tails).to_csv(HERE/'sensor_ranges.csv',index=False)
    rng=np.random.default_rng(341)
    draws=rng.integers(16,size=(10000,16))
    summary, contrasts=[],[]
    for world,g in tab.groupby('world'):
        control=g[g.arm=='original'].set_index('seed').sort_index()
        for arm,group in g.groupby('arm'):
            group=group.set_index('seed').sort_index()
            row=dict(world=world,arm=arm,passes=group.passed.sum(),
                     **group[names+['changed_pct','outside_pct','do_tail_pct','path_changed_pct']].mean().to_dict())
            intervals={}
            for name in names:
                delta=(group[name]-control[name]).to_numpy()
                lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
                contrasts.append(dict(world=world,arm=arm,metric=name,delta=delta.mean(),lo=lo,hi=hi))
                intervals[name]=(delta.mean(),lo,hi)
            d,_,hi=intervals['nh']
            row['nh_gate']=d<=-.05 and hi<0
            row['operation_gate']=(row['nh_gate'] and row['save_pct']>=1 and row['passes']>=4
                                   and max(intervals[k][2] for k in ('nh_min','do_min'))<=0)
            summary.append(row)
    pd.DataFrame(summary).to_csv(HERE/'summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(HERE/'contrasts.csv',index=False)

if __name__=='__main__':
    summarize()
