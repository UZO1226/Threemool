"""Compare a fixed controller with all feasible mixtures of scaled actors."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load(relative, name):
    spec = spec_from_file_location(name, HERE.parent/relative)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prior = load('e201/report.py', 'shield_report')
cap_check = load('e206/run.py', 'clip_audit')
COLUMNS = ['air', 'nh', 'do']
LEGACY = (1000, 1100, 1250)
HIGH = LEGACY + (1500, 1750)
FULL = (800, 900) + HIGH
SHIELDS = (800, 900, 1000, 1100, 1250)
TARGETS = [('shield_actor', 1000), ('selector', 0), ('shield_actor', 1100)]


def load_days(root, prefix):
    frames = []
    for w in ('raw','refit'):
        cap = cap_check.model_cap(root, w, prefix)
        for seed in range(10, 15):
            folder = Path(w)/f'p{prefix}_s{seed}'
            for arm, settings in [('actor', FULL), ('shield_actor', SHIELDS), ('selector', (0,))]:
                for value in settings:
                    exp = 'e201' if arm == 'shield_actor' else 'e199'
                    if arm == 'actor' and value > 1250:
                        exp = 'e210'
                    path = root/exp/folder/f'{arm}_{value}.npz'
                    data = cap_check.read_run(path, cap, True)
                    assert data.groupby('day').member.apply(lambda s: set(s)==set(range(5))).all()
                    means = data.groupby('day')[COLUMNS].mean()
                    means['hits'] = data.groupby('day').hits.sum()
                    frames.append(means.reset_index().assign(model=w,seed=seed,arm=arm,value=value))
    result = pd.concat(frames, ignore_index=True)
    assert result.groupby('day').size().eq(130).all() and result.day.nunique() == 40
    return result


def assess(points, target):
    combos = prior.compare.slice_weights(points, target[0])
    row = dict(air=float(target[0]), nh=float(target[1]), do=float(target[2]),
               min_ref_air=points[:,0].min(), max_ref_air=points[:,0].max(), air_match=len(combos)>0,
               air_win=False, quality_win=False)
    if len(combos):
        values = combos @ points
        i, j = values[:,1:].argmin(axis=0)
        row.update(ref_nh=values[i,1], ref_do=values[j,2], nh_weights=prior.compare.encode(combos[i]),
                   do_weights=prior.compare.encode(combos[j]),
                   air_win=bool(target[1]<values[i,1]-1e-7 and target[2]<=values[j,2]+1e-7))
    weights = prior.minimum_air(points, target[1:])
    row['quality_match'] = weights is not None
    if weights is not None:
        lowest = (weights @ points)[0]
        row.update(quality_air=lowest, saving=lowest-target[0], quality_win=target[0]<lowest-1e-6,
                   quality_weights=prior.compare.encode(weights))
    return row


def run(root):
    out = root/'e210'
    cells, dates, scores = [], [], []
    for prefix in (108,148):
        daily = load_days(root,prefix)
        cells.append(daily.assign(prefix=prefix))
        shield = daily.arm.eq('shield_actor')
        actor = daily.arm.eq('actor')
        original = shield | (actor & daily.value.isin(LEGACY))
        expanded = original | daily.arm.eq('selector') | (actor & daily.value.isin(HIGH))
        ds = pd.DataFrame(index=sorted(daily.day.unique()))
        ds['all'] = True
        ds['review'] = daily[original].groupby('day').hits.sum()==0
        ds['clean'] = daily[expanded].groupby('day').hits.sum()==0
        ds['lower_hits'] = daily[actor & daily.value.isin((800,900))].groupby('day').hits.sum()
        ds.index.name = 'day'
        dates.append(ds.reset_index().assign(prefix=prefix))
        for subset in ('all','review','clean'):
            selected = ds.index[ds[subset]]
            if not len(selected):
                continue
            means = daily[daily.day.isin(selected)].groupby(['model','seed','arm','value'])[COLUMNS].mean()
            for (w,seed), group in means.groupby(level=['model','seed']):
                pts = group.droplevel(['model','seed'])
                for label,grid in [('three',LEGACY),('five',HIGH),('seven',FULL)]:
                    points = pts.loc['actor'].loc[list(grid)].to_numpy()
                    for arm, value in TARGETS:
                        row = assess(points, pts.loc[(arm,value)].to_numpy())
                        scores.append(dict(prefix=prefix,subset=subset,days=len(selected),grid=label,
                                           model=w,seed=seed,arm=arm,value=value,**row))
    table = pd.DataFrame(scores)
    verdicts = []
    for key,g in table.groupby(['prefix','subset','days','grid','arm','value']):
        for test in ('air','quality'):
            complete = g.groupby('seed')[test+'_match'].all()
            passed = g.groupby('seed')[test+'_win'].all()
            failed = (g[test+'_match'] & ~g[test+'_win']).groupby(g.seed).any()
            assert len(g)==10 and len(complete)==5
            verdicts.append((*key,test,complete.sum(),passed.sum(),failed.sum(),5-failed.sum()))
    dec = pd.DataFrame(verdicts,columns=['prefix','subset','days','grid','arm','value','test',
                                         'comparable','win','observed_failure','possible_max'])
    for name,data in [('daily',pd.concat(cells)),('dates',pd.concat(dates)),('comparisons',table),('decisions',dec)]:
        data.to_csv(out/f'{name}.csv',index=False)
    print(dec.query("subset=='clean' and grid=='five'").to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(parser.parse_args().root)
