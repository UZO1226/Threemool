"""Separate ties from regressions and describe the executed command sequences."""
from itertools import product
import numpy as np
import pandas as pd
from mean_schedule import HERE, OUT, old, allowed_days, native, GROUPS


def minutes(x):
    counts = np.stack([(x[:,:,1]>4).sum(1),(x[:,:,2]>2).sum(1)],axis=1)
    return counts.reshape(33,5,2).sum(1)*3


def shape(x):
    a = x[:,:,0]
    u = a[:,1:] - a[:,1:].mean(1,keepdims=True)
    n = x[:,:-1,1] - x[:,:-1,1].mean(1,keepdims=True)
    norm = np.linalg.norm(u,axis=1)*np.linalg.norm(n,axis=1)
    valid = norm>0
    return [valid.sum(), ((u*n).sum(1)[valid]/norm[valid]).mean(),
            (a==0).mean()*100, np.abs(np.diff(a,n=2,axis=1)).mean()]


def main():
    rows, shapes = [], []
    episodes = list(product(allowed_days(),range(5)))
    for world in old.WORLDS:
        for group,seeds in GROUPS.items():
            with np.load(OUT/f'{world}_{group}.npz') as z:
                assert list(zip(z['day'], z['member']))==episodes
                x=z['values']
            solo=[native('full',s,world,episodes) for s in seeds]
            nh,do = (minutes(x[3])-minutes(x[2])).T
            worse=(minutes(x[0]) - np.mean([minutes(t) for t in solo],axis=0))[:,0]>0
            rows.append([world,group,(nh<0).sum(),(do<0).sum(),(do==0).sum(),(do>0).sum(),
                         ((nh<0)&(do<=0)).sum(), ((nh<0)&(do<0)).sum(),worse.sum()])
            for name,path in [('solo',np.concatenate(solo)),('ensemble',x[1]),('schedule',x[0])]:
                shapes.append([world,group,name,*shape(path)])
    for name,data,columns in [('dates',rows,'world group nh_short do_short do_equal do_long nh_short_do_nonincrease both_short primary_nh_long'),
                              ('shapes',shapes,'world group arm nonconstant correlation zero_pct mean_abs_second_difference')]:
        df=pd.DataFrame(data,columns=columns.split())
        df.to_csv(HERE/f'review_{name}.csv',index=False)
        print(df.round(3).to_string(index=False))


if __name__=='__main__':
    main()
