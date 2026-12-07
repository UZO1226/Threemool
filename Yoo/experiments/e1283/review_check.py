"""Compare both policies with synchronized logged air and observed threshold events."""
from pathlib import Path
import filecmp
import sys
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
folder=root/'e1283'
repeat=Path(sys.argv[1])
for name in ('daily.csv','effects.csv','floor_counts.csv','gate.json'):
    assert filecmp.cmp(folder/name,repeat/name,shallow=False)
with np.load(root/'e1260/locked.npz') as z:
    dates=z['days'][68:]
with np.load(root/'e1280/v11.npz') as z:
    np.testing.assert_array_equal(z['days'][45:],dates)
    observed=z['truth'][45:,1:]
with np.load(root/'e1272/v11.npz') as z:
    np.testing.assert_array_equal(z['days'][45:],dates)
    recorded=z['air'][45:,:95]
nh=observed[...,0]>4
do=(observed[...,2:]>2).any(-1)
volume=recorded.sum(1).mean()/4
table=[dict(world='logged',arm='logged',air=volume,nh_min=15*nh.sum(1).mean(),do_min=15*do.sum(1).mean())]
audit=[]
for world in ('v11','past148'):
    with np.load(folder/f'{world}.npz') as z, np.load(repeat/f'{world}.npz') as copy:
        assert set(z.files)==set(copy.files)
        for key in z.files:
            np.testing.assert_array_equal(z[key],copy[key])
        np.testing.assert_array_equal(z['days'],dates)
        for i,alpha in enumerate(z['scales']):
            states=z['states'][i]
            flows=z['flow'][i]
            flags=states[...,0]>4
            extra=flags[1]&~flags[0]
            removed=flags[0]&~flags[1]
            delta=extra.sum((1,2))-removed.sum((1,2))
            audit.append(dict(world=world,alpha=alpha,added=extra.sum(),removed=removed.sum(),up_days=(delta>0).sum(),down_days=(delta<0).sum()))
            for j,arm in enumerate(('A','cross')):
                water=states[j]
                matched=flags[j]&nh[:,None]
                air=flows[j].sum(-1).mean()/4
                table.append(dict(world=world,alpha=alpha,arm=arm,air=air,
                    air_pct_vs_record=100*(air/volume-1),nh_min=15*flags[j].sum(-1).mean(),
                    do_min=15*(water[...,2:]>2).any(-1).sum(-1).mean(),nh_bias=(water[...,0]-observed[:,None,:,0]).mean(),
                    nh_count=flags[j].sum(),matched_nh=matched.sum(),actual_nh=5*nh.sum()))
a,b=pd.DataFrame(table),pd.DataFrame(audit)
a.to_csv('review_absolute.csv',index=False)
b.to_csv('review_crossings.csv',index=False)
print(a.round(3).to_string(index=False))
print(b.to_string(index=False))
