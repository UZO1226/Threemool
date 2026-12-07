"""Compare support and date-paired prediction losses at fixed horizons."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1272_OUT', root/'e1272'))


def summary():
    support, effects, daily = [], [], []
    for world in ('v11','past148'):
        with np.load(out/f'{world}.npz') as z:
            dates, blocks, starts, levels, truth = [z[k] for k in ('days','blocks','starts','levels','truth')]
            predicted = {k:z[k].mean(1) for k in ('recorded','masked')}
        with np.load(root/'e1271'/f'{world}.npz') as z:
            np.testing.assert_array_equal(dates,z['day'])
            ref, early = [z['trace'][list(z['arms']).index(k)] for k in ('baseline','add_early')]
            for i in np.flatnonzero(z['amount'].sum(1)>0):
                date = z['ids'][i]//5
                t = z['event'][i]-3
                left, high, right = early[i,t-1:t+2,0]
                q = max(0,min(high-left,high-right))
                support.append(dict(world=world,day=dates[date],member=z['ids'][i]%5,
                                    nh4_rise=(early[i,:,1]-ref[i,:,1]).max(),peak=q,
                                    days_at_least=sum(levels>=q),same_day=levels[date]>=q))
        for h in (1,4,12):
            methods = {k:v[:,h-1] for k,v in predicted.items()}
            methods['persist'] = truth[:,0]
            actual = truth[:,h]
            for i,d in enumerate(dates):
                daily.append(dict(world=world,day=d,block=blocks[i],start=starts[i],peak=levels[i],
                                  h=h,actual=actual[i],**{k:v[i] for k,v in methods.items()}))
            for name, mask in [('main',levels>=500),('positive',levels>0)]:
                if not mask.any():
                    continue
                group = blocks[mask]
                rng = np.random.default_rng(0)
                draws = np.column_stack([rng.choice(idx,(3000,len(idx))) for b in np.unique(group)
                                         for idx in [np.flatnonzero(group==b)]])
                errors = {k:(v-actual)[mask] for k,v in methods.items()}
                for k, err in errors.items():
                    delta = abs(errors['recorded'])-abs(err)
                    low,high = np.percentile(delta[draws].mean(1),[2.5,97.5])
                    effects.append(dict(world=world,subset=name,h=h,days=sum(mask),method=k,
                                        mae=abs(err).mean(),bias=err.mean(),delta=delta.mean(),low=low,high=high))
    for file,rows in [('support',support),('daily',daily),('effects',effects)]:
        pd.DataFrame(rows).to_csv(out/f'{file}.csv',mode='x',index=False)


if __name__=='__main__':
    summary()
