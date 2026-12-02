"""Choose thresholds on complete date groups, with forward-only sensitivity."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from extend import HERE, OUT, ROOT, SPLITS, T, evaluation
from sweep import THRESHOLDS

GRID = np.sort(np.r_[THRESHOLDS, .1, .2, .35])
BASE = list(GRID).index(.3)
COLS = T.rules.COLS


def read(split):
    draws = []
    for draw in evaluation.DRAWS:
        with np.load(OUT / f'{split}_{draw}.npz') as ext, np.load(ROOT / f'e1096/{split}_{draw}.npz') as old:
            for k in ('day', 'member', 'draw'):
                np.testing.assert_array_equal(ext[k], old[k])
            days = ext['day'][::5]
            np.testing.assert_array_equal(ext['day'], np.repeat(days, 5))
            np.testing.assert_array_equal(ext['member'], np.tile(np.arange(5), len(days)))
            data = {t:v for t,v in zip(THRESHOLDS,old['metrics'][:len(THRESHOLDS)])}
            data.update(zip(ext['theta'][:3], ext['metrics'][:3]))
            neutral = old['metrics'][list(old['names']).index('111')]
            relative = T.rules.relative(np.stack([data[t] for t in GRID]), neutral)
            draws.append(relative.reshape(len(GRID), len(days), 5, 4))
    return days, np.stack(draws).mean(0)


def choose(values):
    valid = np.flatnonzero(T.rules.physical(values))
    return int(valid[-1]) if len(valid) else None


def member_scores(method, block, world, fit, test):
    # fit/test have axes threshold, model member, metric.
    shared = choose(fit.mean(1))
    for selection in ('shared', 'member'):
        members = range(-1, 5) if selection == 'shared' else range(5)
        for m in members:
            idx = shared if selection == 'shared' else choose(fit[:,m])
            stats = test.mean(1) if m == -1 else test[:,m]
            control = stats[BASE]
            ok = idx is not None and bool(T.rules.physical(stats[idx]))
            v = stats[idx] if idx is not None else np.full(4, np.nan)
            diff = v - control
            yield dict(method=method, block=block, world=world, selection=selection, member=m,
                       theta=GRID[idx] if idx is not None else np.nan, passed=ok,
                       extra=bool(ok and diff[0]>=.25),
                       joint=bool(ok and diff[0]>=.25 and (diff[1:]<=0).all()),
                       baseline_pass=bool(T.rules.physical(control)),
                       **dict(zip(COLS,v)), **dict(zip(['diff_'+k for k in COLS], diff)))


def run():
    raw = [read(s) for s in SPLITS[:3]]
    dates = np.concatenate([d for d,_ in raw])
    assert len(dates)==len(np.unique(dates))==142 and (dates[1:]>dates[:-1]).all()
    cube = np.concatenate([x for _,x in raw], axis=1)
    refit_dates, refit = read('dev_refit')
    np.testing.assert_array_equal(refit_dates, raw[-1][0])
    groups = np.repeat(np.arange(1,6), [27,27,27,27,34])
    folds = []
    ranges = []
    for train,test in LeaveOneGroupOut().split(dates, groups=groups):
        g = int(groups[test[0]])
        assert (groups[test]==g).all() and not (groups[train]==g).any()
        ranges.append(dict(block=g, first=dates[test[0]], last=dates[test[-1]], dates=len(test)))
        for method, fit_ids in [('leave', train),('forward',np.flatnonzero(groups<g))]:
            if not len(fit_ids):
                continue
            assert not np.intersect1d(fit_ids,test).size
            if method=='forward':
                assert dates[fit_ids].max()<dates[test].min()
            fit = cube[:,fit_ids].mean(1)
            folds.extend(member_scores(method,g,'raw',fit,cube[:,test].mean(1)))
            if g==5:
                folds.extend(member_scores(method,g,'refit',fit,refit.mean(1)))
    scores=pd.DataFrame(folds)
    scores.to_csv(HERE/'folds.csv',index=False)
    pd.DataFrame(ranges).to_csv(HERE/'dates.csv',index=False)
    grid_rows=[]
    for g in range(1,6):
        worlds={'raw':cube[:,groups==g].mean(1)}
        if g==5:worlds['refit']=refit.mean(1)
        for world,stats in worlds.items():
            for i,t in enumerate(GRID):
                v=stats[i].mean(0)
                grid_rows.append(dict(block=g,world=world,theta=t,passed=bool(T.rules.physical(v)),
                                      **dict(zip(COLS,v)),diff_save=v[0]-stats[BASE,:,0].mean()))
    grid=pd.DataFrame(grid_rows)
    grid.to_csv(HERE/'block_grid.csv',index=False)
    main=scores.query("method=='leave' and world=='raw' and selection=='shared' and member==-1")
    assert len(main)==5
    passes=int(main.passed.sum())
    extra=int(main.extra.sum())
    verdict='반복 전이 및 추가 절감' if passes>=4 and extra>=3 else ('전이 부족' if passes<=1 else '미결')
    mem=scores.query("method=='leave' and world=='raw' and selection=='shared' and member>=0")
    majority=mem.groupby('block').passed.sum()>=3
    mismatches=main.loc[main.passed.to_numpy()!=majority.loc[main.block].to_numpy(),'block'].tolist()
    fine=grid.query('block==5 and theta>=.3 and theta<=.4 and passed')
    details=dict(verdict=verdict,passes=passes,extra=extra,joint=int(main.joint.sum()),
                 baseline=int(main.baseline_pass.sum()),baseline_sensitive=bool(main.baseline_pass.sum()<=3),
                 majority_mismatches=mismatches,fine_max_extra=fine.groupby('world').diff_save.max().to_dict())
    (HERE/'verdict.json').write_text(json.dumps(details,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(details,ensure_ascii=False))


if __name__=='__main__':
    run()
