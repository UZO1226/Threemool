"""Verify exceedance counts by difference histograms and ordered excesses."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1220_OUT',ROOT/'e1220'))
TABLES = Path(os.environ.get('E1220_TABLES',HERE))

def counts(x,grid):
    values,freq=np.unique(x[x>=grid[0]],return_counts=True)
    indices=np.searchsorted(grid,values)
    np.testing.assert_equal(grid[indices],values)
    bins=np.zeros(len(grid),dtype=int)
    bins[indices]=freq
    return bins.sum()-bins.cumsum()

def main():
    split=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    days=split['train'][148:161]+split['train'][168:188]
    scores=pd.read_csv(TABLES/'scores.csv').set_index(['world','group','arm','metric'])
    daily=pd.read_csv(TABLES/'daily.csv').set_index(['world','group','arm','metric','day'])
    prev=pd.read_csv(HERE.parent/'e1218/contrasts.csv')
    assert len(scores)==16 and len(daily)==528 and scores.index.is_unique and daily.index.is_unique
    for world in ('v11','past148'):
        for offset,group in enumerate(['even','odd']):
            for arm,idx in [('full',2),('frozen',5)]:
                with np.load(ROOT/f'e1218/{world}_{group}_{arm}.npz') as z:
                    np.testing.assert_equal(z['day'],np.repeat(days,5))
                    np.testing.assert_equal(z['member'],np.tile(np.arange(5),33))
                    v=z['values']
                vv=[]
                for s in range(offset,8,2):
                    with np.load(ROOT/f'e1210/{world}_{s}.npz') as z:
                        np.testing.assert_equal(z['days'],days)
                        vv.append(z['values'][idx,...,:3])
                vv=np.stack(vv)
                old=prev[(prev.world==world)&(prev.group==group)&(prev.arm==arm)&(prev.ref==arm+'_members')].iloc[0]
                for j,(metric,start) in enumerate([('nh4',4),('do',2)],1):
                    key=world,group,arm,metric
                    row=scores.loc[key]
                    x,y=v[...,j],vv[...,j]
                    with np.load(OUT/('_'.join(key)+'.npz')) as z:
                        grid=z['grid']
                        np.testing.assert_equal(z['days'],days)
                        assert z['ensemble_n']==x.size and z['member_n']==y.size
                        a,b=counts(x,grid),counts(y,grid)
                        np.testing.assert_equal(a,z['ensemble_count'])
                        np.testing.assert_equal(b,z['member_count'])
                        np.testing.assert_equal(grid,np.unique(np.r_[start,x[x>start],y[y>start]]))
                    xy=[np.maximum(q-start,0) for q in (x,y)]
                    ordered=(np.repeat(np.sort(xy[0],axis=None),4)<=np.sort(xy[1],axis=None)).all()
                    diff=(4*a-b)*15/(33*5*4)
                    np.testing.assert_allclose([row.worst_minutes,row.first_worst_level,row.minutes_at_limit,
                                               row.ensemble_max,row.member_max,row.air_pct],
                                              [diff.max(),grid[diff.argmax()],old[metric+'_delta'],x.max(),y.max(),old.air_pct])
                    assert row.tail_pass==ordered and row.pass_with_air==(ordered and old.air_pct<=-1)
                    areas=np.column_stack([q.reshape(-1,33,5,95).mean((0,2)).sum(1)/4 for q in xy])
                    for day,pair in zip(days,areas):
                        np.testing.assert_allclose(daily.loc[key+(day,)].values,pair)
                    np.testing.assert_allclose([row.ensemble_area,row.member_area,row.delta_area],
                                               [*areas.mean(0),(areas[:,0]-areas[:,1]).mean()])
    print('Verified 16 exact profiles against independent raw histograms and ordered excesses, 528 daily records, all original limit-minute and air differences.')

if __name__=='__main__':
    main()
