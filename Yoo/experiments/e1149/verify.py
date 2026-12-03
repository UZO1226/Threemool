"""Separately advance single arms from source rows and check all reported ranks."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from branch import HERE, RAW, TIMES, EVAL, masked, base


def replay(fit, days, forecasts):
    env, floor, fb = base.setup()
    cal = masked.Calendar(env)
    target = fit in EVAL
    load = base.previous.dynamics if target else base.REF.load_dynamics
    env.dyn, digest = load(env, fit)
    ds = [3, 40, 70]
    ms = [0, 1, 3]
    episodes = [(days[d], m) for d,m in zip(ds,ms)]
    tests = 0
    with np.load(RAW/f'fit_{fit}.npz') as saved:
        assert saved['digest'].item() == digest
        for j in (0,3,5):
            t = TIMES[j]
            for mode in range(1 if target else 2):
                integrals = []
                for scale in (1., .9):
                    env.reset(episodes)
                    env.t = t
                    for i, (day, _) in enumerate(episodes):
                        data = env.day_data[day]
                        env.state[i] = data['state'][t]
                        env.prev_zone[i] = data['zone'][t-1]
                        env.prev_air[i] = data['air'][t-1]
                        if not target:
                            profile = cal.profiles([day])[0]
                            for col in masked.FIELDS:
                                env.x['exo'][i,t+1:,col] = data['exo'][t,col]
                            env.x['exo'][i,t+1:,2:4] = profile[t+1:,2:4]
                            env.x['frac'][i,t:] = data['frac'][t-1]
                            if mode:
                                env.x['frac'][i,t:t+12] = forecasts[ds[i],j]
                    total = np.zeros(len(ds))
                    for k in range(t,95):
                        base.advance(env, fb, scale if k<t+12 else 1., floor)
                        total += env.state[:,0]
                    integrals.append(total)
                np.testing.assert_allclose((integrals[1]-integrals[0])/95,
                                           saved['values'][j,mode,ds,ms],rtol=0,atol=1e-10)
                tests += len(ds)
    return tests


def main():
    with np.load(base.ROOT/'e1147/predictions.npz') as z:
        days, shares = z['day'], z['forest']
    checked = sum(replay(fit,days,shares) for fit in (0,EVAL[0]))
    env,_,_ = base.setup()
    level = np.stack([env.day_data[d]['state'][list(TIMES),0] for d in days],axis=1)
    arms = []
    for fits in (base.OLD,EVAL):
        values = []
        for fit in fits:
            with np.load(RAW/f'fit_{fit}.npz') as z:
                np.testing.assert_array_equal(z['day'],days)
                values.append(z['values'])
        arms.extend(np.mean(values,axis=(0,4)).transpose(1,0,2))
    last, forest, target = arms
    all_rows = np.stack([last,forest,level,target])
    rng = np.random.default_rng(1121)
    draws = [np.arange(81)]
    for _ in range(399):
        draws.append([(s+k)%81 for s in rng.integers(81,size=21) for k in range(4)][:81])
    draws.extend(np.array_split(np.arange(81),3))
    results = []
    for ix in draws:
        corr = np.mean([np.corrcoef(rankdata(all_rows[:,j][:,ix],axis=1))[:-1,-1]
                        for j in range(6)],axis=0)
        results.append([*corr,corr[1]-corr[0]])
    values = np.array(results)
    expected = np.vstack([values[0],np.quantile(values[1:400],[.025,.975],axis=0),values[400:]]).T
    out = Path(os.getenv('E1149_TABLES',HERE))
    table = pd.read_csv(out/'ranks.csv').set_index('condition')
    np.testing.assert_allclose(table.loc[['last','forest','NH4','forest minus last']],expected,atol=1e-12)
    checks = [expected[1,0]>=.39,expected[3,1]>0,expected[1,-1]>=.39]
    gates = json.loads((out/'verdict.json').read_text())
    assert [gates[k] for k in ('overall','paired','forward','advance')] == [*checks,all(checks)]
    print(checked,'independently recomputed paired paths; 16 fit arrays, 4 rank rows and verdict verified')


if __name__ == '__main__':
    main()
