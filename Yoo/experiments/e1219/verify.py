"""Verify daily scores against alternate files and certify each minimax optimum."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1219_OUT',ROOT/'e1219'))
TABLES = Path(os.environ.get('E1219_TABLES',HERE))

def main():
    days = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    days = days[148:161]+days[168:188]
    assert len(days)==33 and days[15]<days[16]
    ref = pd.read_csv(HERE.parent/'e1218/daily.csv').set_index(['world','group','arm','day'])
    stats = pd.read_csv(TABLES/'contrasts.csv')
    duals = pd.read_csv(TABLES/'certificates.csv')
    assert len(stats)==40 and len(duals)==96
    assert not stats.duplicated(['group','arm','method','world']).any()
    assert not duals.duplicated(['group','arm','method','world','metric']).any()
    worlds = ['v11','past148']
    for offset,group in enumerate(['even','odd']):
        seeds = list(range(offset,8,2))
        for arm,index in [('full',2),('frozen',5)]:
            with np.load(OUT/f'{group}_{arm}.npz') as z:
                np.testing.assert_equal(z['days'],days)
                np.testing.assert_equal(z['seeds'],seeds)
                np.testing.assert_equal(z['worlds'],worlds)
                members,target = z['members'],z['ensemble']
            for w,world in enumerate(worlds):
                for i,seed in enumerate(seeds):
                    with np.load(ROOT/f'e1210/{world}_{seed}.npz') as z:
                        np.testing.assert_equal(z['days'],days)
                        v = z['values'][index].reshape(33,5,95,-1)
                    scores = np.column_stack([v[...,0].sum((1,2))/20,
                                              (v[...,1]>4).sum((1,2))*3,(v[...,2]>2).sum((1,2))*3])
                    np.testing.assert_allclose(scores,members[w,i])
                for day,row in zip(days,target[w]):
                    np.testing.assert_allclose(ref.loc[world,group,arm,day].values,row)
            subset = stats[(stats.group==group)&(stats.arm==arm)]
            for method,rows in subset.groupby('method'):
                n = 0 if method=='oracle_match' else .01
                p = rows.iloc[0][['p0','p1','p2','p3']].to_numpy(float)
                assert p.min()>=-1e-9 and abs(sum(p)-1)<1e-9
                if method=='uniform':
                    np.testing.assert_equal(p,np.full(4,.25))
                bound,columns = [],[]
                for row in rows.itertuples():
                    np.testing.assert_allclose([row.p0,row.p1,row.p2,row.p3],p)
                    assert row.saving==n
                    w=worlds.index(row.world)
                    for fitting in [True,False]:
                        period = slice(0,16) if fitting and method in ('forward','uniform') else slice(16,33)
                        e = target[w,period].mean(0)
                        m = np.array([v[period].mean(0) for v in members[w]])
                        caps = e*[1-n,1,1]
                        scale = e[0]*.01,15,15
                        if fitting:
                            columns.extend(((m-caps)/scale).T)
                            y = duals[(duals.group==group)&(duals.arm==arm)&(duals.method==method)&(duals.world==row.world)]
                            if method!='uniform':
                                bound.extend(y.set_index('metric').loc[['air','nh4','do'],'dual'])
                        else:
                            mix = sum(pr*mu for pr,mu in zip(p,m))
                            delta = mix-e
                            gap = max((mix-caps)/scale)
                            np.testing.assert_allclose([row.mix_air,row.mix_nh4,row.mix_do],mix)
                            np.testing.assert_allclose([row.air_delta,row.nh4_delta,row.do_delta],delta,atol=1e-7)
                            np.testing.assert_allclose([row.air_pct,row.test_max],[100*delta[0]/e[0],gap],atol=1e-8)
                            assert row.passed==(gap<=1e-8)
                matrix = np.array(columns)
                upper = max(matrix@p)
                np.testing.assert_allclose(rows.fit_max,upper,atol=1e-8)
                if method!='uniform':
                    y=np.array(bound)
                    assert y.min()>=-1e-9 and abs(y.sum()-1)<1e-9
                    np.testing.assert_allclose(min(y@matrix),upper,atol=1e-8,rtol=0)
    print('Verified four daily archives against e1210 and e1218, 40 comparison rows and all 20 primal-dual optimum certificates.')

if __name__=='__main__':
    main()
