"""Measure signed teacher interventions and daily source-to-target overlap."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

FEATURES=['temp','q_in','proposal']


def summarize(days,member,proposal,actual):
    assert proposal.shape==actual.shape==(len(days),95)
    assert np.isfinite(actual).all() and np.isfinite(proposal).all()
    assert len(set(zip(days,member)))==len(days)
    delta=actual-proposal
    cut=delta< -1e-6
    f=pd.DataFrame(dict(day=days,proposal=proposal.mean(1),cut_steps=cut.sum(1),steps=95,
                        down=np.minimum(delta,0).sum(1)*.25,up=np.maximum(delta,0).sum(1)*.25))
    assert f.groupby('day').size().eq(5).all()
    return f.groupby('day').agg(dict(proposal='mean',cut_steps='sum',steps='sum',down='mean',up='mean'))


def read_archive(path):
    with np.load(path) as z:
        return summarize(z['day'],z['member'],z['proposed_air'],z['air'])


def coverage(source,target):
    mean=source.mean(axis=0)
    sd=source.std(axis=0)
    assert np.all(sd>0)
    src=(source-mean)/sd
    dst=(target-mean)/sd
    distance=cdist(src,src)
    np.fill_diagonal(distance,np.inf)
    radius=np.partition(distance,2,axis=1)[:,2]
    tree=cKDTree(src)
    np.testing.assert_allclose(radius,tree.query(src,k=4)[0][:,3])
    inside=(cdist(dst,src)<=radius[None,:]+1e-10).any(axis=1)
    reverse=cKDTree(dst)
    found=np.zeros(len(dst),bool)
    for x,rr in zip(src,radius):
        found[reverse.query_ball_point(x,rr+1e-10)]=True
    np.testing.assert_array_equal(found,inside)
    marginal=(target>=source.min(0))&(target<=source.max(0))
    return np.column_stack((marginal,marginal.all(1),inside))


def report(root):
    out=root/'e205'
    prep=pd.read_pickle(root/'e139/main/prefix148/prepared/data.pkl')
    recorded=prep['data']
    weather=recorded[['temp','q_in']].groupby(recorded.index.strftime('%Y-%m-%d')).mean()
    dates=prep['days']['train']
    rows=[]
    daily=[]
    for seed in range(10,15):
        b=pd.concat([read_archive(out/f's{seed}/days_{start:03d}.npz') for start in (0,36,72)])
        a=read_archive(root/f'e201/raw/p108_s{seed}/shield_actor_1000.npz').loc[dates[108:140]]
        assert list(b.index)==dates[:108] and len(a)==32
        for w in ('raw','refit'):
            with np.load(root/f'e203/s{seed}/{w}/teacher.npz') as z, np.load(root/f'e202/{w}/s{seed}/shield.npz') as teacher:
                np.testing.assert_allclose(z['proposed']+z['correction'],teacher['air'],rtol=0,atol=1e-8)
                tgt=summarize(teacher['day'],teacher['member'],z['proposed'],teacher['air']).join(weather)
            assert list(tgt.index)==prep['days']['val']
            for source,days in [('A',a),('B',b),('C',pd.concat([b,a]))]:
                assert days.index.is_unique and max(days.index)<min(tgt.index)
                ref=days.join(weather)
                flags=coverage(ref[FEATURES].to_numpy(),tgt[FEATURES].to_numpy())
                daily.append(pd.DataFrame(flags,columns=FEATURES+['box','neighbors']).assign(
                    seed=seed,world=w,source=source,day=tgt.index))
                rate=days.cut_steps.sum()/days.steps.sum()
                n_cut=(days.cut_steps>0).sum()
                n_box,n_nn=flags[:,-2:].sum(axis=0)
                rows.append(dict(seed=seed,world=w,source=source,days=len(days),cuts=days.cut_steps.sum(),
                                 rate=rate,cut_days=n_cut,down=days.down.mean(),up=days.up.mean(),
                                 temp=flags[:,0].sum(),inflow=flags[:,1].sum(),proposal=flags[:,2].sum(),
                                 box_days=n_box,neighbor_days=n_nn,
                                 passed=rate>=.02 and n_cut>=10 and n_box>=32 and n_nn>=32))
    df=pd.DataFrame(rows)
    pd.concat(daily).to_csv(out/'overlap_days.csv',index=False)
    df.to_csv(out/'coverage.csv',index=False)
    count=df.groupby(['source','seed']).passed.all().groupby('source').sum()
    print('Two-world gate counts of 5 seeds:',count.to_dict())
    print('Verified 256500 new commands, 15 new archives, 30 source/world/seed rows and 1200 paired day checks.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    report(p.parse_args().root)
