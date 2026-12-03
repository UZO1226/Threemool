"""Summarize paired day-level costs of action averaging and whole-policy mixing."""
import numpy as np
import pandas as pd
from ensemble import old, allowed_days, native, OUT, TABLES, GROUPS, ARMS

def daily(values):
    air, nh4, do = np.moveaxis(values, -1, 0)
    return np.stack([air.sum(1)*.25, (nh4>4).sum(1)*15, (do>2).sum(1)*15], axis=-1).reshape(-1,5,3).mean(1)

def main():
    days = allowed_days()
    episodes = [(d,m) for d in days for m in range(5)]
    rows, comparisons = [], []
    for world in old.WORLDS:
        for group,seeds in GROUPS.items():
            levels = {}
            for arm in ARMS:
                with np.load(OUT/f'{world}_{group}_{arm}.npz') as z:
                    np.testing.assert_equal(z['seeds'],seeds)
                    assert list(zip(z['day'],z['member'])) == episodes
                    levels[arm] = daily(z['values'])
                levels[arm+'_members'] = np.mean([daily(native(arm,s,world,episodes)) for s in seeds],axis=0)
            for label, scores in levels.items():
                rows.extend([[world,group,label,day,*score] for day,score in zip(days,scores)])
            for a,b in [('full','full_members'),('frozen','frozen_members'),('full','frozen')]:
                x,y = levels[a],levels[b]
                limits = np.array([.99,1,1])
                by_day = (x <= limits*y).all(axis=1)
                joint = (x.mean(0) <= limits*y.mean(0)).all()
                comparisons.append([world,group,a,b,100*(x[:,0].mean()/y[:,0].mean()-1),
                                    *(x-y).mean(0),by_day.sum(),joint])
    TABLES.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows,columns='world group arm day air nh4 do'.split()).to_csv(TABLES/'daily.csv',index=False)
    out = pd.DataFrame(comparisons,columns='world group arm ref air_pct air_delta nh4_delta do_delta days_joint passed'.split())
    out.to_csv(TABLES/'contrasts.csv',index=False)
    print(out.round(2).to_string(index=False))

if __name__ == '__main__':
    main()
