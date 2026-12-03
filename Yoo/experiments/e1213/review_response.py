"""Recalculate finite responses, including their direction and a common feasibility mask."""
from pathlib import Path
import numpy as np
import pandas as pd
from history_probe import inputs

root = Path('/home/jio/fcsrl_src/results')
rows = []
for world in ('v11','past148'):
    with np.load(root/f'e1212/{world}_observations.npz') as z:
        sim,real = z['sim'],z['real']
    x = inputs(sim,real)
    feasible = ((x[...,0,None]-x[...,11:])>=-1e-5).all((0,3))
    delta = (real.astype(float)-sim)[...,[0,11,12]]
    h = np.linalg.norm(delta[...,1:],axis=-1)
    l = abs(delta[...,0])
    step = np.minimum(l,h).mean()
    print(world, 'SD, level error, history length, matched length, level shorter, all nonnegative',
          real[...,[0,11,12]].astype(float).std((0,1)),l.mean(),h.mean(),step,(l<h).mean(),feasible.mean())
    for seed in range(8):
        with np.load(root/f'e1213/{world}_{seed}.npz') as z:
            q = z['commands']
        for arm,(a,cl,ch,b,ml,mh) in zip(('full','frozen','prior'),q):
            dl,dh = ml-a,mh-a
            g0,g1,g2 = [abs(v[feasible]-b[feasible]).mean() for v in (a,cl,ch)]
            rows.append([world,arm,seed,abs(dl).mean()/step,abs(dh).mean()/step,abs(ch-a).mean(),
                         (dl*np.sign(delta[...,0])).mean()/step,g0>0 and g1<=g0/2 and g1<g2,
                         abs(dl[feasible]).mean()>abs(dh[feasible]).mean()])
out = pd.DataFrame(rows,columns='world arm seed level_per_unit history_per_unit natural_history_move signed_level_per_unit feasible_primary feasible_matched'.split())
out.to_csv(Path(__file__).with_name('review_response.csv'),index=False)
print(out.groupby(['world','arm']).mean().round(3).to_string())
for arm,d in out.groupby('arm'):
    print(arm,'common-mask paired gates',d.groupby('seed')[['feasible_primary','feasible_matched']].all().sum().to_dict())
