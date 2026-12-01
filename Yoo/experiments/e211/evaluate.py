"""Match mean executed air and jointly attainable water quality for threshold rules."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e210'))
import evaluate as operating

METRICS = ['air','nh','do']
RULES = ['actor'] + [f'rule_{t}_{m}_{b}' for t in (30,35,40) for m in (125,250) for b in (0,1)]


def day_scores(path, expected):
    with np.load(path) as z:
        np.testing.assert_array_equal(z['day'], np.repeat(expected,5))
        np.testing.assert_array_equal(z['member'], np.tile(range(5),40))
        air, nh, do = [z[k] for k in ('air','nh4','max_do')]
        assert all(v.shape==(200,95) and np.isfinite(v).all() for v in (air,nh,do))
        cells = pd.DataFrame(dict(day=z['day'],air=air.sum(axis=1)/4,
                                  nh=(nh>4).sum(axis=1)*15,do=(do>2).sum(axis=1)*15))
    return cells.groupby('day')[METRICS].mean()


def run(root):
    masks = pd.read_csv(HERE/'dates.csv')
    frames, results = [], []
    for prefix, d in masks.groupby('prefix'):
        dates = sorted(d.day)
        assert dates==d.day.tolist() and len(dates)==40
        subsets = dict(all_dates=d.day,replay=d.loc[d.replay_free,'day'],
                       low_inflow=d.loc[d.low_inflow,'day'],both=d.loc[d.replay_free & d.low_inflow,'day'])
        for world in ('raw','refit'):
            for seed in range(10,15):
                cell = Path(world)/f'p{prefix}_s{seed}'
                data = {}
                for name in [*RULES,'selector']:
                    if name in ('actor','selector'):
                        path = root/'e199'/cell/('actor_1000.npz' if name=='actor' else 'selector_0.npz')
                    else:
                        path = root/'e211'/cell/(name+'.npz')
                    data[name] = day_scores(path,dates)
                    frames.append(data[name].reset_index().assign(prefix=prefix,model=world,seed=seed,policy=name))
                for subset,keep in subsets.items():
                    points = np.stack([data[n].loc[keep].mean().to_numpy() for n in RULES])
                    target = data['selector'].loc[keep].mean().to_numpy()
                    row = operating.assess(points,target)
                    w = operating.prior.compare.best_at_cap(points,target[0],target[2]+1e-7)
                    match = w is not None and w @ points[:,1]<=target[1]+1e-7
                    row.update(counter=bool(match), counter_weights=operating.prior.compare.encode(w) if match else '',
                               cross=bool(row['air_match'] and not row['air_win'] and not match))
                    assert not (match and row['air_win'])
                    results.append(dict(prefix=prefix,model=world,seed=seed,subset=subset,days=len(keep),**row))
    scores=pd.DataFrame(results)
    totals=[]
    for key,g in scores.groupby(['prefix','subset','days']):
        pair=g.groupby('seed')
        assert len(g)==10 and len(pair)==5
        totals.append((*key,*[int(pair[k].all().sum()) for k in
                              ('air_match','air_win','counter','quality_match','quality_win')]))
    totals=pd.DataFrame(totals,columns=['prefix','subset','days','both_match','selector_wins','rule_counters',
                                        'quality_match','air_saved'])
    for name,v in [('daily',pd.concat(frames)),('comparisons',scores),('decisions',totals)]:
        v.to_csv(root/'e211'/f'{name}.csv',index=False)
    print(totals.to_string(index=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
