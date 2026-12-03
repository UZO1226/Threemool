"""Pair every projected schedule with its own untreated trajectory."""
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = Path('/home/jio/fcsrl_src/results')
rows = []
for world in ('v11','past148'):
    blocks = []
    for seed in range(8):
        name = f'{world}_{seed}.npz'
        with np.load(root/'e1210'/name) as a, np.load(root/'e1211'/name) as b:
            np.testing.assert_array_equal(a['days'], b['days'])
            src = a['values'][[2,5,0,6],:,:,:3]
            dst = b['values'][:4]
        dx = dst[...,0]-src[...,0]
        up = (dx.min(-1)>=-1e-6)&(dx.max(-1)>1e-6)
        down = (dx.max(-1)<=1e-6)&(dx.min(-1)<-1e-6)
        assert (up ^ down).all()
        blocks.append(np.stack([up, dx.sum(-1)/4, 15*((dst[...,1]>4).sum(-1)-(src[...,1]>4).sum(-1))],axis=-1))
    data = np.concatenate(blocks,axis=1)
    for i,arm in enumerate(('full','frozen','prior','record')):
        for flag,label in [(1,'up'),(0,'down')]:
            group = data[i,data[i,:,0]==flag]
            if len(group):
                rows.append([world,arm,label,len(group),*group[:,1:].mean(0)])
result = pd.DataFrame(rows,columns='world arm direction n delta_air_m3 delta_nh4_min'.split())
result.to_csv(here/'review_direction.csv',index=False)
print(result.round(2).to_string(index=False))
