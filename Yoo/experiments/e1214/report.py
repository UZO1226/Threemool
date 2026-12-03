"""Compare the closed-loop intervention to frozen controls on paired days and seeds."""
from itertools import product
import runpy
import numpy as np
import pandas as pd
from anchored import HERE,OUT,TABLES,BASELINE,WORLDS,allowed_days

CONTROLS = ('full_native','full_half','frozen_native','frozen_half','full_zero','record')
NAMES = ('full_ref','frozen_ref')+CONTROLS
PAIRS = [(0,b) for b in (7,2,3,6,1)]+[(1,b) for b in (7,4,5,6)]
METRICS = ('air_m3','nh4_min','do_min')


def main():
    days = allowed_days()
    daily = np.empty((2,8,len(NAMES),len(days),3))
    for w,s in product(range(2),range(8)):
        name = f'{WORLDS[w]}_{s}.npz'
        with np.load(OUT/name) as z, np.load(BASELINE/name) as src:
            np.testing.assert_equal(z['days'],days)
            np.testing.assert_equal(src['days'],days)
            ix = [src['arms'].tolist().index(a) for a in CONTROLS]
            v = np.concatenate((z['values'][...,:3],src['values'][ix,...,:3]))
        air,nh,do = v.transpose(3,0,1,2)
        ep = np.stack([air.sum(-1)/4,15*(nh>4).sum(-1),15*(do>2).sum(-1)],axis=-1)
        daily[w,s] = ep.reshape(len(NAMES),33,5,3).mean(2)
    av = daily.mean(3)
    weights = runpy.run_path(str(HERE.parent/'e1121/report.py'))['weights'](np.array(days))
    seeds = np.vstack([np.arange(8),np.random.default_rng(198).integers(8,size=(399,8))])
    draws = np.stack([np.einsum('wsadk,d->wak',daily[:,ss],wt)/8 for ss,wt in zip(seeds,weights)])
    levels = pd.DataFrame(av.mean(1).reshape(-1,3),index=pd.MultiIndex.from_product([WORLDS,NAMES],names=['world','arm']),columns=METRICS)
    gates,diffs = [],[]
    for a,b in PAIRS:
        passes = (av[:,:,a]<=av[:,:,b]*[.99,1,1]).all(0)
        for s,row in enumerate(passes):
            gates.append([NAMES[a],NAMES[b],s,*row,all(row)])
        delta = draws[:,:,a]-draws[:,:,b]
        for w,k in product(range(2),range(3)):
            diffs.append([NAMES[a],NAMES[b],WORLDS[w],METRICS[k],delta[0,w,k],*np.quantile(delta[1:,w,k],[.025,.975])])
    TABLES.mkdir(parents=True,exist_ok=True)
    levels.to_csv(TABLES/'levels.csv')
    pd.DataFrame(diffs,columns='arm ref world metric delta lo hi'.split()).to_csv(TABLES/'contrasts.csv',index=False)
    sd = pd.DataFrame(gates,columns='arm ref seed saves nh4 do joint'.split())
    sd.to_csv(TABLES/'seeds.csv',index=False)
    print(levels.round(2))
    print(sd.groupby(['arm','ref'])[['saves','nh4','do','joint']].sum())


if __name__=='__main__':
    main()
