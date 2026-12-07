"""Bound how many commands could have crossed the calibrated boundary."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

root = Path('/home/jio/fcsrl_src/results')
with np.load(root/'e1287/inputs.npz') as z:
    days = z['days'].astype('datetime64[D]')
    air = z['zone'][:,None,:95]
    state = z['state'][:,None,:95]
fold = np.argsort(np.argsort(days)) % 3
records = []
for context in (True,False):
    gaps = []
    for k in range(3):
        te,ca,ref = [fold == (k+j)%3 for j in range(3)]
        gaps.extend(np.abs(days[te,None]-days[ref]).min(1).astype(int))
        def coords(flow):
            total = flow.sum(-1)
            parts = [np.log1p(total),*(flow[...,i]/total for i in range(1,5))]
            if context:
                parts += [np.broadcast_to(x,total.shape) for x in (state[...,0], state[...,2:].max(-1))]
            return np.stack(parts,-1)
        x = coords(air)
        dim = x.shape[-1]
        lib = x[ref].reshape(-1,dim)
        sigma = np.maximum(lib.std(0),([.01]*5+[.1]*2)[:dim])
        def distance(a):
            return cdist(a.reshape(-1,dim)/sigma,lib/sigma).min(1).reshape(a.shape[:-1])
        d = distance(x[te])
        tau = np.percentile(distance(x[ca]),95)
        for model in ('legacy','mapped'):
            with np.load(root/'e1289'/f'{model}.npz') as z:
                fixed,rank = z['flows'][1]
            for name,flow in [('uniform',.982*air),('fixed',fixed),('rank',rank)]:
                shift = np.linalg.norm((coords(flow)[te]-x[te])/sigma,axis=-1)
                for day,step,near in zip(days[te],shift,d):
                    records.append((context,k,model,name,day,tau,step.ravel(),near.ravel(),
                                    np.mean(near+step>tau),np.mean(near>tau)))
    print('calendar availability of nearest reference day',np.unique(gaps,return_counts=True))
df = pd.DataFrame(records,columns='context fold model arm day threshold shift distance bound logged'.split())
for key,g in df.groupby(['context','model','arm']):
    step = np.concatenate(g['shift'].tolist())
    base = np.concatenate(g.distance.tolist())
    print(key,'move p50/max',np.median(step),step.max(),'base p50/p90',np.quantile(base,[.5,.9]),'upper pct',100*g.bound.mean())
g = df.query("context and model=='legacy' and arm=='fixed'")
print('logged zero days, above 20%, top five share',sum(g.logged==0),sum(g.logged>.20),g.logged.nlargest(5).sum()/g.logged.sum())
df.drop(columns=['shift','distance']).to_csv(Path(__file__).with_name('review_bounds.csv'),index=False)
