"""Verify resets, intermediate recursive calls, daily rows and paired intervals."""
import numpy as np
import pandas as pd
from branch_length import base, root, out, lengths
daily=pd.read_csv(out/'daily.csv').set_index(['world','chemical','h','date']).sort_index()
ci=pd.read_csv(out/'contrasts.csv').set_index(['world','chemical'])
_,records=base.experiment.load_development(None)
for world in ('v11','past148'):
    slow=base.experiment.fast.Dynamics(base.experiment.WORLDS[world])
    with np.load(out/f'{world}.npz') as z:
        dates,blocks,paths,actual,ratios=(z[k] for k in ('days','blocks','paths','observed','ratio'))
    with np.load(root/'e1284'/f'{world}.npz') as z:
        np.testing.assert_array_equal(paths[-1],z['states'][2,2])
        np.testing.assert_array_equal(actual,z['states'][2,0,:,0])
    for k,h in enumerate(lengths):
        np.testing.assert_array_equal(paths[k,:,:,::h],paths[0,:,:,::h])
        for d,t,m in [(0,3,1),(22,38,4),(44,87,0)]:
            rec=records[dates[d]]
            zone,previous=rec['zone'][t],rec['zone'][t-1]
            scale=ratios[d,m]
            def evaluate(st,a,b):
                return slow.step(st[None],rec['exo'][t:t+1],a[None],b[None],np.array([m]))[0]
            obs=rec['state'][t]
            state=obs if t%h==0 else paths[k,d,m,t-1]
            delta=evaluate(state,zone*scale,previous*scale)-evaluate(obs,zone,previous)
            np.testing.assert_allclose(paths[k,d,m,t],np.maximum(0,rec['state'][t+1]+delta),rtol=0,atol=1e-9)
    rng=np.random.default_rng(0)
    groups=[np.flatnonzero(blocks==b) for b in sorted(set(blocks))]
    ids=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
    weights=np.array([np.bincount(draw,minlength=45) for draw in ids])/45
    for chem,limit in [('nh',4),('do',2)]:
        for k,h in enumerate(lengths):
            vals=[]
            for d,day in enumerate(dates):
                x=paths[k,d,...,0] if chem=='nh' else paths[k,d,...,2:].max(-1)
                y=actual[d,:,0] if chem=='nh' else actual[d,:,2:].max(-1)
                vals.append([abs(x-y).sum()/475,3*((x>limit).sum()-5*(y>limit).sum())])
            vals=np.array(vals)
            tab=daily.loc[(world,chem,h)].loc[dates]
            np.testing.assert_allclose(tab,vals,atol=1e-10)
            if h==1: one=vals[:,0].copy()
        delta=vals[:,0]-one
        np.testing.assert_allclose(ci.loc[(world,chem)],np.r_[delta.mean(),np.quantile(weights@delta,[.025,.975])],atol=1e-10)
    print(world,'all reset boundaries, full-day replay, 12 scalar transitions, 360 daily contrasts and both intervals checked')
