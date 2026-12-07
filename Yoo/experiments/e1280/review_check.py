"""Post-review comparisons from measured states and member trajectories."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from report import events, root, out

target = Path(sys.argv[1])
base, horizons = [], []
steps = np.arange(95)
with np.load(root/'e1260/locked.npz') as z:
    strata = z['blocks'][23:]
for world in ('v11','past148'):
    with np.load(out/f'{world}.npz') as z:
        paths, truth, dates = z['paths'], z['truth'], z['days']
    y = events(truth[:,1:])
    held = truth[:,12*(steps//12)]
    f,n,o,b = events(paths).mean(axis=2)
    h = events(held).astype(float)
    i = list(dates).index('2021-09-29')
    print(world, 'Sep29 observed and free-run maxima', truth[i,:,0].max(), paths[0,i,:,:,0].mean(0).max())
    for lead in range(1,13):
        ix = (steps>=12) & (steps%12==lead-1)
        err = paths[3,:,:,:,0] - truth[:,None,1:,0]
        print(world,lead,'NH4 median B,H',np.median(abs(err[:,:,ix])),np.median(abs(held[:,ix,0]-truth[:,1:,0][:,ix])))
    for half,sl in [('first',slice(0,45)),('second',slice(45,None))]:
        groups = strata[sl]
        rng = np.random.default_rng(0)
        draws = np.column_stack([rng.choice(ix,(3000,len(ix))) for g in np.unique(groups)
                                 for ix in [np.flatnonzero(groups==g)]])
        for k,end in enumerate(['NH4','DO']):
            label = y[sl,:,k]
            row = dict(world=world,half=half,endpoint=end)
            scores = {}
            for name,arm in [('F',f),('O',o),('B',b),('H',h),('Z',np.zeros_like(f))]:
                v = arm[sl,:,k]
                scores[name] = ((v-label)**2).mean(1)
                row[name] = scores[name].mean()
                if name in ('F','B'):
                    hits = ((v>=.5)&label).sum()
                    row.update({name+'_hits':hits,name+'_recall':hits/label.sum(),name+'_precision':hits/(v>=.5).sum(),
                                name+'_missed_days':((v.sum(1)==0)&label.any(1)).sum(),name+'_minutes_ratio':v.sum()/label.sum(),
                                name+'_rank':spearmanr(v.sum(1),label.sum(1)).statistic})
            row.update(actual=label.sum(),event_days=label.any(1).sum())
            for ref in ('Z','H'):
                diff = scores['F']-scores[ref]
                row['F-'+ref] = diff.mean()
                row['low_'+ref],row['high_'+ref] = np.quantile(diff[draws].mean(1),[.025,.975])
            base.append(row)
            for lead in range(1,13):
                ix = (steps>=12) & (steps%12==lead-1)
                horizons.append(dict(world=world,half=half,endpoint=end,minutes=lead*15,
                    B=((b[sl,:,k][:,ix]-label[:,ix])**2).mean(),H=((h[sl,:,k][:,ix]-label[:,ix])**2).mean()))
pd.DataFrame(base).to_csv(target/'review_baselines.csv',index=False)
pd.DataFrame(horizons).to_csv(target/'review_horizons.csv',index=False)
