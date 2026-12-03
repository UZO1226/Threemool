"""Partition the change between the two realized schedules by averaging switch orders."""
import runpy
import numpy as np
import pandas as pd
from replay_times import HERE,OUT,TABLES,WORLDS,SOURCES,allowed_days

METRICS = ('air_m3','nh4_min','do_min')


def main():
    days = allowed_days()
    effects = np.empty((2,8,2,33,6,3))
    frequency = np.empty((2,8,2,33))
    names = ('total','high','other','interaction','high_first','high_last')
    for w,world in enumerate(WORLDS):
        for s in range(8):
            with np.load(OUT/f'{world}_{s}.npz') as z:
                v = z['values']
                frequency[w,s] = z['high'].reshape(2,33,5,95).mean((2,3))
            air,n,d = v.reshape(6,33,5,95,3).transpose(4,0,1,2,3)
            outcomes = np.stack([air.sum((2,3))/20,(n>4).sum((2,3))*3,(d>2).sum((2,3))*3],axis=-1)
            base,both = outcomes[:2]
            for j in range(2):
                h,l = outcomes[2+j*2:4+j*2]
                high = ((h-base)+(both-l))/2
                rest = ((l-base)+(both-h))/2
                effects[w,s,j] = np.stack([both-base,high,rest,both-h-l+base,h-base,both-l],axis=1)
                np.testing.assert_allclose(high+rest,both-base,atol=1e-7,rtol=0)
    TABLES.mkdir(parents=True,exist_ok=True)
    rows,gates = [],[]
    av = effects.mean(3)
    for s in range(8):
        flags = []
        for w,world in enumerate(WORLDS):
            for j,source in enumerate(SOURCES):
                total,high = av[w,s,j,:2,1]
                share = frequency[w,s,j].mean()
                checks = (total>0,high>total/2,high>share*total)
                rows.append([world,source,s,share,total,high,*checks,all(checks)])
                flags.append(all(checks))
        gates.append([s,all(flags)])
    pd.DataFrame(rows,columns='world mask seed fraction total_nh high_nh positive majority concentrated pass_cell'.split()).to_csv(TABLES/'seed_cells.csv',index=False)
    pd.DataFrame(gates,columns=['seed','passed']).to_csv(TABLES/'seeds.csv',index=False)
    weights = runpy.run_path(str(HERE.parent/'e1121/report.py'))['weights'](np.array(days))
    ss = np.vstack([np.arange(8),np.random.default_rng(198).integers(8,size=(399,8))])
    draws = np.stack([np.einsum('wsjdek,d->wjek',effects[:,ix],wt)/8 for ix,wt in zip(ss,weights)])
    rows = []
    for w,world in enumerate(WORLDS):
        for j,source in enumerate(SOURCES):
            for e,effect in enumerate(names):
                for k,metric in enumerate(METRICS):
                    x = draws[:,w,j,e,k]
                    rows.append([world,source,effect,metric,x[0],*np.quantile(x[1:],[.025,.975])])
    pd.DataFrame(rows,columns='world mask effect metric delta lo hi'.split()).to_csv(TABLES/'effects.csv',index=False)
    print('Passed seeds:',sum(b for s,b in gates),'/ 8')
    print('Mean high fraction:',frequency.mean((1,3)))
    print('Mean total, high, other, interaction, high-first and high-last NH4:',av.mean(1)[:,:,:,1])


if __name__=='__main__':
    main()
