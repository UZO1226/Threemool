"""Compare residual smoothing on fixed native paths and on its own closed-loop paths."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
here = Path(__file__).resolve().parent

def smooth(x):
    return (x + np.concatenate([x[:,:1], x[:,:-1]], axis=1)) / 2

def d2(x):
    return np.diff(x, n=2, axis=1)

def variation(x):
    return np.abs(d2(x)).mean()

rows = []
for world in ('v11','past148'):
    for seed in range(8):
        filename = f'{world}_{seed}.npz'
        with np.load(root/'e1210'/filename) as a, np.load(root/'e1230'/filename) as b:
            arms, native, filtered = a['arms'].tolist(), a['values'], b['values']
            np.testing.assert_array_equal(a['days'], b['days'])
        for i, arm in enumerate(('full','frozen')):
            air, nh, do, prior, residual = native[arms.index(arm+'_native')].transpose(2,0,1)
            newair, newnh, newdo, newprior, newraw = filtered[i].transpose(2,0,1)
            effective = smooth(newraw)
            offline = 4500*(1 + np.clip(prior + smooth(residual), -1, 1))
            np.testing.assert_allclose(newair,4500*(1+np.clip(newprior+effective,-1,1)),rtol=0,atol=.002)
            delta = (newair-air).mean()
            dp = 4500*(newprior-prior).mean()
            dr = 4500*(effective-residual).mean()
            dc = ((newair-4500*(1+newprior+effective))-(air-4500*(1+prior+residual))).mean()
            np.testing.assert_allclose(delta, dp+dr+dc, atol=.001)
            rows.append([world,seed,arm,delta,dp,dr,dc,(newnh>4).mean()*1425-(nh>4).mean()*1425,
                         (newnh-nh).mean(),np.corrcoef(d2(prior).ravel(),d2(residual).ravel())[0,1],
                         variation(offline),variation(air),variation(newair),variation(residual)*4500,
                         variation(effective)*4500,(air==0).mean(),(newair==0).mean()])
df = pd.DataFrame(rows, columns='world seed arm delta prior residual clip nh_minutes nh_conc corr offline_d2 native_d2 filter_d2 native_res_d2 filter_res_d2 zero_before zero_after'.split())
df.to_csv(here/'review_feedback.csv',index=False)
for (world,arm), g in df.groupby(['world','arm'],sort=False):
    m=g.mean(numeric_only=True)
    print(world,arm,'worse air/nh',sum(g.delta>0),sum(g.nh_minutes>0),'offline pooled/average seed %',100*(m.offline_d2/m.native_d2-1),100*(g.offline_d2/g.native_d2-1).mean(),m.round(4).to_dict())
