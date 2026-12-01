"""Paired date- and seed-level air and quality metrics, and teacher-path checks."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ARMS = ('raw_obs','learned','random','native','shield')
METRICS = ['air','nh','do']


def labels(root):
    prep = root/'e139/main'
    early = pd.read_pickle(prep/'prefix108/prepared/data.pkl')
    later = pd.read_pickle(prep/'prefix148/prepared/data.pkl')
    q = later['data'].q_in.groupby(later['data'].index.strftime('%Y-%m-%d')).mean()
    threshold = np.quantile(q.loc[early['days']['train']], .75)
    return pd.DataFrame([dict(day=d, previous_flow=q.loc[(pd.Timestamp(d)-pd.Timedelta(days=1)).strftime('%Y-%m-%d')],
                              cutoff=threshold) for d in later['days']['val']]).assign(
        group=lambda t: np.where(t.previous_flow>t.cutoff,'high','ordinary'))


def days(path):
    with np.load(path) as z:
        table = pd.DataFrame(dict(day=z['day'],member=z['member'],
                                  air=z['air'].sum(1,dtype=float)*.25,
                                  nh=(z['nh4']>4).sum(1)*15,do=(z['max_do']>2).sum(1)*15))
        assert z['air'].shape==(200,95) and np.isfinite([z[k] for k in ('air','nh4','max_do')]).all()
        assert len(table.drop_duplicates(['day','member']))==200
    return table.groupby('day')[METRICS].mean().sort_index()


def report(root,out):
    groups = labels(root)
    groups.to_csv(out/'groups.csv', index=False)
    blocks, mechanism, errors = [], [], []
    for seed in range(10,15):
        for world in ('raw','refit'):
            folder=out/f's{seed}'/world
            old=root/'e202'/world/f's{seed}'
            scores={arm:days((old if arm in ('native','shield') else folder)/f'{arm}.npz') for arm in ARMS}
            for ref in ('native','shield','raw_obs','random'):
                diff=(scores['learned']-scores[ref]).reset_index().merge(groups,on='day',validate='one_to_one')
                assert len(diff)==40 and diff[METRICS].notna().all().all()
                for group in ('all','ordinary','high'):
                    sub=diff if group=='all' else diff[diff.group==group]
                    v=sub[METRICS].mean()
                    passed=(v.air < -1e-6 and v.nh <= 1e-8 and v.do <= 1e-8) if len(sub) else None
                    blocks.append(dict(seed=seed,world=world,ref=ref,group=group,n=len(sub),**v.to_dict(),passed=passed))
            with np.load(folder/'teacher.npz') as z, np.load(old/'native.npz') as native, np.load(old/'shield.npz') as shield:
                np.testing.assert_array_equal(native['day'],shield['day'])
                np.testing.assert_array_equal(native['member'],shield['member'])
                direct=z['correction']
                feedback=z['proposed']-native['air']
                np.testing.assert_allclose(direct+feedback,shield['air']-native['air'],atol=1e-8,rtol=0)
                t=pd.DataFrame(dict(day=native['day'],direct=direct.sum(1)*.25,feedback=feedback.sum(1)*.25,
                                    upward=direct.clip(min=0).sum(1)*.25,downward=direct.clip(max=0).sum(1)*.25))
                tt=t.groupby('day').mean().reset_index().merge(groups,on='day',validate='one_to_one')
                mechanism.append(tt.assign(seed=seed,world=world))
                for arm in ('zero','learned','raw_obs','random'):
                    errors.append(dict(seed=seed,world=world,arm=arm,mae=z[arm].mean()))
    df=pd.DataFrame(blocks)
    df.to_csv(out/'contrasts.csv',index=False)
    pd.concat(mechanism).to_csv(out/'decomposition.csv',index=False)
    pd.DataFrame(errors).to_csv(out/'teacher_mae.csv',index=False)
    primary=df[df.group=='all'].pivot(index='seed',columns=['world','ref'],values='passed')
    print('two-world counts',primary.T.groupby(level='ref').all().T.sum().to_dict())
    print('both controls and worlds',primary.loc[:,pd.IndexSlice[:,['raw_obs','random']]].all(axis=1).sum())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    report(args.root,args.out)
