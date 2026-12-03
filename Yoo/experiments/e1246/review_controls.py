"""Recompute predicted gaps, closed-loop contrasts and sign-family minima."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import null_space

root = Path('/home/jio/fcsrl_src/results')
here = Path(__file__).resolve().parent
rows = []
for seed in range(8):
    with np.load(root/f'e1242/update_{seed}.npz') as fit, np.load(root/f'e1246/update_{seed}.npz') as z:
        steps = z['steps']
        gradients = fit['half'].mean(0)
        predicted = steps @ gradients.T
        np.testing.assert_allclose(predicted, z['predicted'])
        if seed == 2:
            assert np.all(steps == steps[0])
            continue
        air = fit['steps'][1]
        gram = fit['gram']
        constraint = np.stack([gram @ air, gradients[0]])
        n = null_space(constraint/np.linalg.norm(constraint,axis=1,keepdims=True))
        eig,v = np.linalg.eigh(n.T @ gram @ n)
        idx = np.flatnonzero(eig > eig[-1]*1e-8)[-16:]
        basis = n @ v[:,idx]
        c = (basis.T @ gram @ steps[0])/eig[idx]
        component = basis.T @ gradients[1]
        discrete_floor = z['center'] @ gradients[1] - np.abs(c*component).sum()
        sphere_floor = z['center'] @ gradients[1] - np.sqrt((eig[idx] @ c**2) * ((1/eig[idx]) @ component**2))
        print('seed',seed,'projected minus sign and sphere minima',predicted[0,1]-discrete_floor,predicted[0,1]-sphere_floor)
        np.testing.assert_allclose(predicted[1:5,1]+predicted[5:,1],2*(z['center'] @ gradients[1]),atol=1e-8)
    for world in ('v11','past148'):
        with np.load(root/f'e1246/{world}_{seed}.npz') as z:
            v=z['values']
        air=v[...,0].sum(2).mean(1)/4
        nh=(v[...,1]>4).sum(2).mean(1)*15
        for i in range(1,9):
            rows.append([seed,world,i,predicted[i,1]-predicted[0,1],nh[i]-nh[0],air[i]-air[0],air[0]])
df=pd.DataFrame(rows,columns='seed world control pred nh air projected_air'.split())
cut=df[df.world=='v11'].pred.quantile([1/3,2/3]).to_numpy()
df['third']=np.searchsorted(cut,df.pred,side='left')+1
df.to_csv(here/'review_controls.csv',index=False)
print('boundaries',cut)
for w,g in df.groupby('world'):
    print(w,'range/means/ratio/correlations/air count/pct',g.pred.min(),g.pred.max(),g[['pred','nh','air']].mean().tolist(),g.nh.mean()/g.pred.mean(),g.nh.corr(g.pred),np.mean([h.nh.corr(h.pred) for _,h in g.groupby('seed')]),sum(g.air<0),100*g.air.mean()/g.projected_air.mean())
    print(g.groupby('seed').pred.mean().round(2).tolist())
    for k,h in g.groupby('third'):
        print('third',k,len(h),sum(h.nh>0),h.nh.mean())
