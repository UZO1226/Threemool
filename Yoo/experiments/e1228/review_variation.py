"""Check successive within-day NH4 differences against the review."""
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = Path('/home/jio/fcsrl_src/results/e1212')
rows = []
for name,world,key in [('measured','v11','real'),('v11','v11','sim'),('past148','past148','sim')]:
    with np.load(root/f'{world}_observations.npz') as src:
        x = src[key][:,:,0].reshape(33,5,95).astype(float)
        if key=='real':
            np.testing.assert_array_equal(x,np.repeat(x[:,:1],5,axis=1))
            x = x[:,:1]
    v = np.diff(x,axis=-1)
    curvature = np.diff(v,axis=-1)
    corr = np.corrcoef(v[...,:-1].ravel(),v[...,1:].ravel())[0,1]
    t = np.arange(4,93)
    hold = x[...,t-1]
    line = 2*hold-x[...,t-2]
    ratio = abs(hold-x[...,t]).mean()/abs(line-x[...,t]).mean()
    rows.append((name,abs(v).mean(),abs(curvature).mean(),corr,ratio))
tab = pd.DataFrame(rows,columns='source first_abs second_abs increment_correlation hold_to_trend_mae'.split())
tab.to_csv(here/'review_variation.csv',index=False)
print(tab.to_string(index=False))
