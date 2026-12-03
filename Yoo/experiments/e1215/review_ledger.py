"""Compare event accounting and command substitution on the same time masks."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results/e1215')
rows = []
for world in ('v11','past148'):
    for seed in range(8):
        with np.load(root/f'{world}_{seed}.npz') as z:
            v,masks = z['values'],z['high']
        air = v[1,...,0]-v[0,...,0]
        event = (v[...,1]>4).astype(float)
        endpoints = event[1]-event[0]
        for j,name in enumerate(('altered','native')):
            mask = masks[j]
            h,l = event[2+2*j:4+2*j]
            high_effect = ((h-event[0])+(event[1]-l))/2
            rest_effect = endpoints-high_effect
            def minutes(x):
                return x.sum()/len(mask)*15
            rows.append([world,name,seed,len(mask),mask.sum(),(~mask).sum(),
                         event[0][mask].sum(),event[0].sum(),event[1][mask].sum(),event[1].sum(),
                         minutes(mask*endpoints),air[mask].sum(),air[~mask].sum(),
                         minutes(high_effect*~mask),minutes(rest_effect*mask)])
df = pd.DataFrame(rows,columns='world mask seed paths high other n_in n_all a_in a_all ledger air_in air_out high_effect_out other_effect_in'.split())
out = []
for (world,mask),d in df.groupby(['world','mask'],sort=False):
    t = d.sum(numeric_only=True)
    out.append([world,mask,t.n_in/t.n_all,t.a_in/t.a_all,d.ledger.mean(),t.air_in/t.high,t.air_out/t.other,d.high_effect_out.mean(),d.other_effect_in.mean()])
tab = pd.DataFrame(out,columns='world mask native_fraction altered_fraction ledger_min air_delta_high air_delta_other high_effect_out_min other_effect_in_min'.split())
for key,d in df.groupby(["world","mask"]):
    print("equal seed",key,*[round(v.mean(),3) for v in (d.n_in/d.n_all,d.a_in/d.a_all,d.air_in/d.high,d.air_out/d.other)])
tab.to_csv(Path(__file__).with_name('review_ledger.csv'),index=False)
print(tab.round(3).to_string(index=False))
