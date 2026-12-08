"""Check the archived paths, including repayment choice and volume at every step."""
import numpy as np
import pandas as pd
from timing import root, out, names, models, Dynamics

z = np.load(root/'e1287/inputs.npz')
obs, zone, exo, days, groups = [z[k] for k in ('state','zone','exo','days','blocks')]
table = pd.read_csv(out/'daily.csv').set_index(['model','arm','date'])
effects = pd.read_csv(out/'effects.csv', dtype={'arm':str})
opportunity = pd.read_csv(out/'opportunities.csv').set_index(['model','date'])
assert len(table)==1170 and len(effects)==92 and len(opportunity)==90
rng = np.random.default_rng(0)
draw = np.column_stack([rng.choice(g,(3000,len(g))) for label in np.unique(groups)
                        for g in [np.flatnonzero(groups==label)]])
d,m,t = np.indices((45,5,95)).reshape(3,-1)
for model in models:
    arc = np.load(out/f'{model}.npz')
    states,flows = arc['states'],arc['flows']
    np.testing.assert_array_equal(arc['arms'],names)
    np.testing.assert_array_equal(arc['days'],days)
    np.testing.assert_array_equal(arc['blocks'],groups)
    pre = np.where((t==0)[:,None],obs[d,0],states[0,d,m,(t-1).clip(0)])
    eligible = ((t<=78)&(pre[:,0]>4)&(pre[:,2:].max(1)<=2)&(zone[d,t].sum(1)>0)).reshape(45,5,95)
    opening = np.where(eligible.any(-1),eligible.argmax(-1),-1)
    np.testing.assert_array_equal(opening,arc['opening'])
    dynamics = Dynamics(models[model])
    facts = np.load(root/f'e1287/{model}.npz')['factual']
    for a,label in enumerate(names):
        raw = zone[d,t]
        expected = np.ones(len(d)) if a==1 else np.full(len(d),.982)
        expected = expected.reshape(45,5,95)
        if a>=2:
            for i,j in np.argwhere(opening>=0):
                k = opening[i,j]
                duration = int(label) if label!='H' else next(
                    (age for age in range(4,12) if states[a,i,j,k+age-1,0]<=4),12)
                if label=='H':
                    assert duration == arc['sensor_lag'][i,j]
                    np.testing.assert_array_equal(states[a,i,j],states[duration-2,i,j])
                expected[i,j,k] = 1.
                debt = .018 * zone[i,k].sum()/4
                for step in range(k+duration,95):
                    volume = zone[i,step].sum()/4
                    returned = min(debt,.018*volume)
                    if volume>0: expected[i,j,step] -= returned/volume
                    debt -= returned
                    if debt<=0: break
                assert abs(debt)<1e-8 and abs(arc['terminal'][a-2,i,j]-debt)<1e-8
        np.testing.assert_allclose(flows[a,d,m,t],raw*expected[d,m,t,None],rtol=0,atol=1e-9)
        prev = np.where((t==0)[:,None],zone[d,0],flows[a,d,m,(t-1).clip(0)])
        prior = np.where((t==0)[:,None],obs[d,0],states[a,d,m,(t-1).clip(0)])
        pred = dynamics.step(prior,exo[d,t],flows[a,d,m,t],prev,m)
        np.testing.assert_allclose(states[a,d,m,t],np.maximum(0,obs[d,t+1]+(pred-facts[d,m,t])),rtol=0,atol=1e-10)
    assert (arc['sensor_lag'][opening<0]==-1).all() and abs(arc['terminal']).max()<1e-8
    arm_cost = np.stack([15*(states[...,0]>4).sum(-1),15*(states[...,2:]>2).any(-1).sum(-1)],axis=-1)
    # Explicit list of the ten eligible realized choices, excluding L and H.
    options = arm_cost[[0,*range(2,11)]]
    lowest = np.empty_like(arm_cost[0])
    counts = np.zeros((45,5),int)
    for i,j in np.ndindex(45,5):
        choices = options[:,i,j]
        base = arm_cost[0,i,j]
        lowest[i,j] = [min(x) for x in choices.T]
        counts[i] += [opening[i,j]>=0,(choices==lowest[i,j]).all(1).any(),
                      ((choices[:,0]<base[0])&(choices[:,1]<=base[1])).any(),*(lowest[i,j]<base)]
    np.testing.assert_array_equal(opportunity.loc[model].loc[days].values,counts)
    costs = np.concatenate([arm_cost,lowest[None]]).mean(2)
    volumes = flows.sum(-1).sum(-1)/4
    for a,label in enumerate([*names,'minimum']):
        values = np.column_stack([costs[a],volumes[a if a<12 else 0].mean(1)])
        np.testing.assert_allclose(table.loc[model,label].loc[days].values,values)
    for row in effects[effects.model==model].itertuples():
        k = ([*names,'minimum']).index(row.arm)
        delta = (costs[k]-costs[names.index(row.base)])[:,int(row.metric=='max_do')]
        np.testing.assert_allclose([row.delta,row.lo,row.hi],
            [delta.mean(), *np.percentile(delta[draw].mean(1),[2.5,97.5])],atol=1e-10)
    print(model, states.shape[:-1], 'all step, event, volume, cost and interval checks passed.')
