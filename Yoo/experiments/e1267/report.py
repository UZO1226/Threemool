"""Compare applied daily trajectories and count which local tests tightened."""
from pathlib import Path
import csv
import os
import numpy as np

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1267_OUT',root/'e1267'))
arms=('joint_A','joint_M','mean_M','margin_M')
metrics=('air_pct','nh4_min','do_min')
pairs=(('joint_M','linked_A'),('joint_M','full_M'),('joint_M','joint_A'),
       ('joint_A','full_A'),('mean_M','full_M'),('margin_M','full_M'))


def save(name,rows):
    with (out/name).open('x') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def daily(t):
    measures=np.stack((t[:,:,0].sum(1)/4,(t[:,:,1]>4).sum(1)*15,(t[:,:,2]>2).sum(1)*15),axis=-1)
    return measures.reshape(90,5,3).mean(1)


def compare(a,b):
    diff=a-b
    diff[...,0]=100*(a[...,0]/b[...,0]-1)
    return diff


def main():
    with np.load(root/'e1260/locked.npz') as z:
        mask=z['blocks']>0
        days,blocks=z['days'][mask],z['blocks'][mask]
    rng=np.random.default_rng(0)
    ix=np.column_stack([rng.choice(g,(3000,len(g))) for g in [np.where(blocks==i)[0] for i in range(1,5)]])
    calendar=days.astype('datetime64[D]')
    windows=[np.arange(i,i+7) for i in range(84) if (calendar[i+6]-calendar[i])==np.timedelta64(6,'D')]
    assert windows
    daily_rows, effects, changes=[],[],[]
    for w in ('v11','past148'):
        values={}
        for arm,folder,name in [('linked_A',root/'e1258','A'),('full_A',root/'e1265','full5'),
                                ('full_M',root/'e1265','full5_M'),*[(a,out,a) for a in arms]]:
            with np.load(folder/f'{w}_{name}.npz') as z:
                offset=23 if arm=='linked_A' else 0
                np.testing.assert_array_equal(days,z['day'][offset:])
                values[arm]=daily(z['trace'][5*offset:])
                if arm in arms:
                    for j,stage in enumerate(('base','conflict')):
                        removed=z['removed'][:,:,j]
                        changes.append(dict(world=w,arm=arm,stage=stage,candidates=removed.sum(),
                                            episode_steps=(removed>0).sum(),episodes=removed.any(1).sum(),
                                            days=removed.reshape(90,5,-1).any(axis=(1,2)).sum()))
            for date,row in zip(days,values[arm]):
                daily_rows.append(dict(world=w,arm=arm,day=date,air_m3=row[0],nh4_min=row[1],do_min=row[2]))
        for arm,ref in pairs:
            a,b=values[arm],values[ref]
            lo,hi=np.quantile(compare(a[ix].mean(1),b[ix].mean(1)),[.025,.975],axis=0)
            delta=compare(a.mean(0),b.mean(0))
            one=compare((a.sum(0)-a)/89,(b.sum(0)-b)/89)
            week=np.stack([compare((a.sum(0)-a[g].sum(0))/83,(b.sum(0)-b[g].sum(0))/83) for g in windows])
            for k,col in enumerate(metrics):
                effects.append(dict(world=w,arm=arm,ref=ref,metric=col,delta=delta[k],low=lo[k],high=hi[k],
                                    one_lo=one[:,k].min(),one_hi=one[:,k].max(),week_lo=week[:,k].min(),
                                    week_hi=week[:,k].max(),weeks=len(windows)))
    for name,rows in [('daily.csv',daily_rows),('effects.csv',effects),('tightened.csv',changes)]:
        save(name,rows)
if __name__=='__main__':
    main()
