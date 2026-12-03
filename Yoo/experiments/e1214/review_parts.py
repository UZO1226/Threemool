"""Independently align pre-action NH4 with all three actor outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from anchored import ARMS,BASELINE,OUT,WORLDS,allowed_days,old

def main():
    days = allowed_days()
    _,records = old.load_development(None)
    initial = np.repeat([records[d]['state'][0,0] for d in days],5)
    rows = []
    for world in WORLDS:
        for seed in range(8):
            name = f'{world}_{seed}.npz'
            with np.load(OUT/name) as z, np.load(BASELINE/name) as src:
                x = z['values']
                orig = src['values'][[2,5]]
                np.testing.assert_array_equal(src['arms'][[2,5]],['full_native','frozen_native'])
                np.testing.assert_array_equal(z['days'],src['days'])
            for i,arm in enumerate(ARMS):
                a = x[i]
                before = np.column_stack([initial,a[:,:-1,1]])
                increase = 15*((a[:,:,1]>4).sum(1)-(orig[i,:,:,1]>4).sum(1)).mean()
                for j,component in enumerate(('prior','current','reference'),start=3):
                    v = a[:,:,j]
                    corr = np.corrcoef(before.ravel(),v.ravel())[0,1]
                    skip = np.corrcoef(before[:,1:].ravel(),v[:,1:].ravel())[0,1]
                    rows.append([world,arm,seed,component,v.mean(),corr,skip,increase])
    df = pd.DataFrame(rows,columns='world arm seed component mean corr corr_skip_first nh4_change_min'.split())
    df.to_csv(Path(__file__).with_name('review_parts.csv'),index=False)
    print(df[df.arm=='full'].groupby(['world','component'])[['mean','corr','corr_skip_first']].mean().round(4))
    print(df[(df.arm=='full')&(df.component=='current')].pivot(index='seed',columns='world',values='nh4_change_min').round(1))

if __name__=='__main__':
    main()
