"""q20 하루 운전의 가동 확률을 교정하고 다음 기간의 기대 운전을 비교한다."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e1160'))
from transfer import ARMS, ROOT, METRICS, changes, stats
from review_seeds import block_upper

OUT = Path(os.getenv('E1161_OUT', ROOT/'e1161'))
TABLES = Path(os.getenv('E1161_TABLES', HERE))


def probability(upper):
    ratios = np.ones_like(upper)
    np.divide(stats.LIMIT,upper,out=ratios,where=upper>0)
    return np.minimum(1,ratios.min(axis=-1))


def calibrate():
    with np.load(ROOT/'e1160/calibration.npz') as data:
        dates = data['day'].astype('datetime64[D]')
        daily = data['daily'][:,:2]
    assert len(dates)==27 and dates[-1]==np.datetime64('2021-08-21')
    risks = (daily-daily[:,:1])[...,1:]
    offsets = (dates-dates[0]).astype(int)
    rows, lock = [], {}
    for seed in [*range(500),1121]:
        upper = block_upper(risks,offsets,seed,399)[:,1]
        p = probability(upper)
        hard = np.all(upper <= stats.LIMIT+1e-12,axis=1).astype(float)
        for i,arm in enumerate(ARMS):
            rows.append([seed,arm,p[i],hard[i],*upper[i]])
            if seed==1121:
                lock[arm] = {'partial':p[i], 'binary':hard[i]}
    frame = pd.DataFrame(rows,columns=['seed','arm','partial','binary',*METRICS[1:]])
    frame.to_csv(OUT/'seed_probabilities.csv',index=False)
    frame[frame.seed<500].groupby('arm')[['partial','binary']].quantile(
        [.05,.5,.95]).rename_axis(['arm','quantile']).to_csv(TABLES/'stability.csv')
    path = OUT/'locked.json'
    path.write_text(json.dumps(lock,indent=2)+'\n')


def evaluate():
    lock=json.loads((OUT/'locked.json').read_text())
    with np.load(ROOT/'e1160/evaluation.npz') as data:
        dates = data['day']
        assert len(dates)==27 and np.min(dates).astype('datetime64[D]')==np.datetime64('2021-08-24')
        endpoint = changes(dates,data['daily'][:,:2])[:,:,1]
    common=min(lock['F']['partial'],lock['H']['partial'])
    outcomes={}
    operating=[]
    safe={}
    for i,arm in enumerate(ARMS):
        modes=dict(lock[arm])
        if arm in ('F','H'):
            modes['common']=common
        for mode,p in modes.items():
            curve=endpoint[:,i]*p
            safe[arm,mode]=bool(np.all(curve[0,1:]<=stats.LIMIT+1e-12))
            outcomes[arm,mode]=curve
            for k,metric in enumerate(METRICS):
                values=curve[:,k]
                operating.append([mode,arm,p,metric,*stats.summary(values),np.quantile(values[1:],.95)])
    comparisons={a+'_partial_minus_binary':outcomes[a,'partial']-outcomes[a,'binary'] for a in ARMS}
    for mode in ('common','partial'):
        comparisons['F_minus_H_'+mode]=outcomes['F',mode]-outcomes['H',mode]
    pairs=[]
    for name,curve in comparisons.items():
        for k,metric in enumerate(METRICS):
            pairs.append([name,metric,*stats.summary(curve[:,k])])
    columns=['metric','point','lo','hi','draws']
    pd.DataFrame(operating,columns=['mode','arm','p',*columns,'upper95']).to_csv(TABLES/'operating.csv',index=False)
    pd.DataFrame(pairs,columns=['contrast',*columns]).to_csv(TABLES/'contrasts.csv',index=False)
    passed={a:safe[a,'partial'] and np.quantile(comparisons[a+'_partial_minus_binary'][1:,0],.025)>0 for a in ('H','N')}
    representation=all(safe[a,'common'] for a in ('F','H')) and np.quantile(comparisons['F_minus_H_common'][1:,0],.025)>0
    result={'H_N_both_improve_within_caps':bool(all(passed.values())),
            'F_over_H_common_exposure':bool(representation)}
    (TABLES/'verdict.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    {'calibrate':calibrate,'evaluate':evaluate}[sys.argv[1]]()
