"""Check recorded inputs, all rank intervals, and individual trajectories."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from forward import base, RAW, TIMES, EVAL, masked
from forward_report import NAMES, PAIRS, TABLES


def path_check(fit, days, shares):
    env, floor, fb = base.setup()
    target = fit in EVAL
    loader = base.previous.dynamics if target else base.REF.load_dynamics
    env.dyn, digest = loader(env, fit)
    ids = [1,31,52]
    members = [1,2,3]
    calendar = masked.Calendar(env)
    checked = 0
    with np.load(RAW/f'fit_{fit}.npz') as z:
        assert z['digest'].item() == digest
        for j in (0,3,5):
            t = TIMES[j]
            for mode in range(1 if target else 3):
                totals = []
                for factor in (1.,.9):
                    env.reset([(days[i],m) for i,m in zip(ids,members)])
                    env.t = t
                    for k,i in enumerate(ids):
                        day = days[i]
                        d = env.day_data[day]
                        env.state[k] = d['state'][t]
                        env.prev_air[k] = d['air'][t-1]
                        env.prev_zone[k] = d['zone'][t-1]
                        if not target:
                            for c in masked.FIELDS:
                                env.x['exo'][k,t+1:,c] = d['exo'][t,c]
                            env.x['exo'][k,t+1:,2:4] = calendar.means[t+1:,2:4]
                            env.x['frac'][k,t:] = d['frac'][t-1]
                            if mode == 1:
                                env.x['frac'][k,t:t+12] = shares[i,j]
                            if mode == 2:
                                env.x['frac'][k,t:t+12] = d['frac'][t:t+12]
                    total = np.zeros(len(ids))
                    for s in range(t,95):
                        base.advance(env,fb,factor if s<t+12 else 1.,floor)
                        total += env.state[:,0]
                    totals.append(total)
                np.testing.assert_allclose((totals[1]-totals[0])/95,z['values'][j,mode,ids,members],atol=1e-11,rtol=0)
                checked += len(ids)
    return checked


def verify():
    env,_,_ = base.setup()
    with np.load(RAW/'inputs.npz') as z:
        days, shares, states, priorities = (z[k] for k in ('day','shares','states','priorities'))
        assert len(z['train'])==81 and z['train'][-1]<days[0]
    for i,day in enumerate(days):
        nh = env.day_data[day]['state'][:,0].astype(np.float32)
        for j,t in enumerate(TIMES):
            np.testing.assert_array_equal(states[i,j,[0,-2,-1]],[nh[t],nh[t]-nh[t-1],nh[t]-nh[t-4]])
    bank = base.REF.bank()
    idx=[0,28,53]
    with np.load(base.REF.OUT/'calibration.npz') as ref:
        for k,arm in enumerate(('feasibility','head')):
            for j in (0,5):
                s=states[idx,j]
                sig=base.REF.signals(bank[arm],s)
                def pct(col,v):
                    return ((col<v).mean()+(col<=v).mean())/2
                for row,i in enumerate(idx):
                    value=(pct(ref['nh4'][j],s[row,0])+np.mean([
                           pct(ref[arm][j,m],sig[row,m]) for m in range(32)]))/2
                    np.testing.assert_allclose(value,priorities[k,j,i],atol=1e-7,rtol=0)
    path_count = sum(path_check(fit,days,shares) for fit in (0,EVAL[0]))
    groups = []
    for fits in (base.OLD,EVAL):
        arrays = []
        for fit in fits:
            with np.load(RAW/f'fit_{fit}.npz') as z:
                np.testing.assert_array_equal(z['day'],days)
                arrays.append(z['values'])
        groups.append(np.mean(arrays,axis=(0,4)).transpose(1,0,2))
    bank = np.concatenate([groups[0],states[:,:,0].T[None],priorities,groups[1]])
    rng=np.random.default_rng(1121)
    stats=[]
    for indices in np.array_split(np.arange(54),2):
        dates=days[indices].astype('datetime64[D]').astype(int)
        span=dates[-1]-dates[0]+1
        lookup=dict(zip(dates-dates[0],indices))
        draws=[indices]
        for _ in range(399):
            offsets=[(s+i)%span for s in rng.integers(span,size=(span+3)//4) for i in range(4)][:span]
            draws.append([lookup[o] for o in offsets if o in lookup])
        stats.append(np.array([np.mean([np.corrcoef(rankdata(bank[:,j][:,draw],axis=1))[:-1,-1]
                                        for j in range(6)],axis=0) for draw in draws]))
    table=pd.read_csv(TABLES/'ranks.csv').set_index(['period','condition'])
    for period,v in zip(('equal_periods','first27','later27'),[np.mean(stats,axis=0),*stats]):
        items=dict(zip(NAMES,v.T))
        items.update({a+'-'+b:items[a]-items[b] for a,b in PAIRS})
        for key,x in items.items():
            np.testing.assert_allclose(table.loc[(period,key),:].to_numpy(),
                                       [x[0],*np.percentile(x[1:],[2.5,97.5])],atol=1e-12)
    eq=table.loc['equal_periods']
    expected={'forest_absolute':bool(eq.loc['forest','point']>=.39)}
    expected.update({a+'-'+b:bool(eq.loc[a+'-'+b,'lo']>0) for a,b in PAIRS[:4]})
    expected['forest_gate']=all(expected[k] for k in ('forest_absolute','forest-last','forest-N'))
    expected['representation_gate']=expected['F-H'] and expected['F-N']
    assert expected==json.loads((TABLES/'verdict.json').read_text())
    print(f'{path_count} paired paths, 324 historical NH4 inputs, 12 frozen representation comparisons, 33 rank rows and 7 verdict entries verified')


if __name__=='__main__':
    verify()
