"""Check pure-policy counts and the air-only convex-hull bound from raw paths."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path('/home/jio/fcsrl_src/results')
HERE = Path(__file__).resolve().parent


def metrics(paths):
    return np.stack([paths[...,0].sum(2).mean(1)/4,
                     (paths[...,1]>4).sum(2).mean(1)*15,
                     (paths[...,2]>2).sum(2).mean(1)*15],axis=1)


def air_bound(savings):
    # With two worlds a maximizer can be pure or a mixture of two intersecting lines.
    best = max(0., savings.min(axis=0).max())
    gap = savings[0]-savings[1]
    for i,x in enumerate(gap):
        for j,y in enumerate(gap[:i]):
            if x*y < 0:
                w = y/(y-x)
                best = max(best, w*savings[0,i]+(1-w)*savings[0,j])
    lp=linprog([0.]*10+[-1.],A_ub=np.column_stack([-savings,np.ones(2)]),b_ub=[0,0],
               A_eq=[[1.]*10+[0.]],b_eq=[1],bounds=[(0,1)]*10+[(None,None)])
    assert lp.success
    np.testing.assert_allclose(best,-lp.fun,atol=1e-8)
    return best


def main():
    rows=[]
    for period in ('early','late'):
        for seed in range(8):
            world_levels=[]
            for w in ('v11','past148'):
                if period=='early':
                    with np.load(ROOT/f'e1247/early_{w}_{seed}.npz') as z:
                        m=metrics(z['values'])
                else:
                    with np.load(ROOT/f'e1246/{w}_{seed}.npz') as z, np.load(ROOT/f'e1242/{w}_{seed}.npz') as base:
                        m=np.vstack((metrics(base['values'][:1]),metrics(z['values'])))
                world_levels.append(m)
            arr=np.stack(world_levels)
            savings=100*(arr[:,:1,0]-arr[:,:,0])/arr[:,:1,0]
            worst=savings[:,1:].min(0)
            water=(arr[:,1:,1:]<=arr[:,:1,1:]+1e-8).all((0,2))
            rows.append([period,seed,sum(worst>=1-1e-8),sum(worst>0),sum(water),worst.max(),air_bound(savings)])
    frame=pd.DataFrame(rows,columns='period seed save1 save_positive water_count best_updated_pure best_mix_with_original'.split())
    frame.to_csv(HERE/'review_limits.csv',index=False)
    print(frame.to_string(index=False))


if __name__=='__main__':
    main()
