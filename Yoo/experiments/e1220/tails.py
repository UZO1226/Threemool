"""Exact empirical concentration-duration curves on the archived closed-loop paths."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e1218'))
from ensemble import GROUPS, ARMS, old, native, allowed_days

OUT = Path(os.environ.get('E1220_OUT', old.root/'e1220'))
TABLES = Path(os.environ.get('E1220_TABLES', HERE))
WORLDS = ('v11','past148')
THRESHOLDS = {'nh4':4., 'do':2.}
MINUTES = 95*15


def curve(x,y,start):
    a,b = np.sort(x,axis=None),np.sort(y,axis=None)
    assert b.size==4*a.size and np.isfinite(a).all() and np.isfinite(b).all()
    grid = np.unique(np.r_[start,a[a>=start],b[b>=start]])
    na = a.size-np.searchsorted(a,grid,side='right')
    nb = b.size-np.searchsorted(b,grid,side='right')
    return grid,na,nb


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    days = allowed_days()
    episodes = [(d,m) for d in days for m in range(5)]
    rows,day_rows = [],[]
    for world in WORLDS:
        for group,seeds in GROUPS.items():
            for arm in ARMS:
                with np.load(old.root/f'e1218/{world}_{group}_{arm}.npz') as z:
                    np.testing.assert_equal(z['seeds'],seeds)
                    assert list(zip(z['day'],z['member']))==episodes
                    values = z['values']
                members = np.stack([native(arm,s,world,episodes) for s in seeds])
                assert values.shape==(165,95,3) and members.shape==(4,*values.shape)
                air_ratio = values[...,0].mean()/members[...,0].mean()
                for j,(metric,start) in enumerate(THRESHOLDS.items(),1):
                    a,b = values[...,j],members[...,j]
                    grid,na,nb = curve(a,b,start)
                    difference = 4*na-nb
                    peak = difference.argmax()
                    factor = MINUTES/b.size
                    ad = np.maximum(a-start,0).reshape(33,5,95).sum((1,2))*.25/5
                    bd = np.maximum(b-start,0).reshape(4,33,5,95).sum((0,2,3))*.25/20
                    np.testing.assert_allclose(np.diff(grid) @ (difference[:-1]*factor/60),(ad-bd).mean(),atol=1e-9)
                    np.savez_compressed(OUT/f'{world}_{group}_{arm}_{metric}.npz',
                                        grid=grid,ensemble_count=na,member_count=nb,
                                        ensemble_n=a.size,member_n=b.size,days=days)
                    rows.append([world,group,arm,metric,100*(air_ratio-1),difference[0]*factor,
                                 difference[peak]*factor,grid[peak],a.max(),b.max(),ad.mean(),bd.mean(),
                                 (ad-bd).mean(),difference.max()<=0,air_ratio<=.99 and difference.max()<=0])
                    day_rows.extend([[world,group,arm,metric,d,x,y] for d,x,y in zip(days,ad,bd)])
    scores = pd.DataFrame(rows,columns='world group arm metric air_pct minutes_at_limit worst_minutes first_worst_level ensemble_max member_max ensemble_area member_area delta_area tail_pass pass_with_air'.split())
    scores.to_csv(TABLES/'scores.csv',index=False)
    pd.DataFrame(day_rows,columns='world group arm metric day ensemble_area member_area'.split()).to_csv(TABLES/'daily.csv',index=False)
    print(scores.round(4).to_string(index=False))

if __name__=='__main__':
    main()
