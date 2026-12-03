"""Compare frozen daily schedules under the smaller paired volume."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1207'))
from replay import allowed_days, old, schedules, simulate

OUT=Path(os.environ.get('E1244_OUT',old.root/'e1244'))
NAMES=('native_projected','native_bias','native_air','projected_bias_budget','bias_matched','projected_air_budget','air_matched')
PERIODS={'early':old.root/'e1242/review_early','late':old.root/'e1242'}


def compare(seed):
    dates=allowed_days()
    _,data=old.load_development(None)
    for w,p in old.WORLDS.items():
        env=old.HistoryEnv({d:data[d] for d in dates},old.fast.FastDynamics(p/'surrogate.pkl'))
        for period,folder in PERIODS.items():
            days=dates[:16] if period=='early' else dates[16:]
            episodes=[(d,m) for d in days for m in range(5)]
            with np.load(folder/f'{w}_{seed}.npz') as z:
                assert list(zip(z['day'],z['member']))==episodes
                projected,air=z['values'][[2,1]]
            with np.load(old.root/f'e1243/review_bias/{w}_{period}_{seed}.npz') as z:
                assert list(zip(z['day'],z['member']))==episodes
                bias=z['values']
            native=np.stack((projected,bias,air))
            controls=[schedules(native[[0,i],:,:,0])[2:4] for i in (1,2)]
            plans=np.concatenate([native[...,0],*controls])
            values=simulate(env,episodes,plans)
            np.testing.assert_allclose(native,values[:3],atol=1e-8,rtol=0)
            vols=values[...,0].sum(2)*.25
            for i,first in ((1,3),(2,5)):
                budget=np.minimum(vols[0],vols[i])
                for arm in (first,first+1):
                    np.testing.assert_allclose(vols[arm],budget,atol=1e-6,rtol=0)
            old.put(OUT/f'{w}_{period}_{seed}.npz',dict(values=values,arms=NAMES,day=np.repeat(days,5),member=np.tile(range(5),len(days))))
    print('completed',seed,flush=True)


def summarize():
    levels=[]
    contrasts=[]
    scales=[]
    for s in range(8):
        for w in old.WORLDS:
            for p in PERIODS:
                with np.load(OUT/f'{w}_{p}_{s}.npz') as z:
                    v=z['values']
                vols=v[...,0].sum(2)/4
                counts=np.stack(((v[...,1]>4).sum((1,2)),(v[...,2]>2).sum((1,2))),axis=1)
                times=counts*15/v.shape[1]
                for i,arm in enumerate(NAMES):
                    levels.append([s,w,p,arm,vols[i].mean(),*times[i]])
                for j,start in ((1,3),(2,5)):
                    name=('bias','air')[j-1]
                    for i,k in ((0,start),(j,start+1)):
                        ratios=vols[k]/vols[i]
                        scales.append([s,w,p,name,NAMES[i],*np.quantile(ratios,[0,.5,1]),ratios.mean()])
                    for mode,a,b in [('native',0,j),('matched',start,start+1)]:
                        diff=counts[a]-counts[b]
                        contrasts.append([s,w,p,name,mode,(vols[a]-vols[b]).mean(),*(15*diff/v.shape[1]),bool(np.all(diff<0))])
    pd.DataFrame(levels,columns=['seed','world','period','arm','air','nh','do']).to_csv(OUT/'levels.csv',index=False)
    pd.DataFrame(scales,columns=['seed','world','period','pair','source','min_scale','median_scale','max_scale','mean_scale']).to_csv(OUT/'scales.csv',index=False)
    score=pd.DataFrame(contrasts,columns=['seed','world','period','comparator','mode','air_diff','nh_diff','do_diff','passed'])
    score.to_csv(OUT/'scores.csv',index=False)
    m=score.query("mode=='matched'")
    print(m.groupby(['world','period','comparator']).agg({'nh_diff':'mean','do_diff':'mean','passed':'sum'}))
    print(m.groupby(['period','comparator','seed']).passed.all().groupby(level=[0,1]).sum())


if __name__=='__main__':
    demo=schedules(np.array([[[6.,2.]],[[0.,4.]]]))
    np.testing.assert_equal(demo[2:4,0],[[3,1],[0,4]])
    OUT.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(compare,range(8)))
    summarize()
