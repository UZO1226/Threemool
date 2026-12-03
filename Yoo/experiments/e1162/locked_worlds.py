"""고정 q20 가동 확률을 세 구역 배분의 기존 폐루프에 적용한다."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1160'))
from transfer import ROOT, stats, METRICS
sys.path.insert(0,str(HERE.parent/'e1137'))
from worlds import REF, WORLDS

ARMS = ('F','H','N')
OUT = Path(os.getenv('E1162_OUT', ROOT/'e1162'))
TABLES = Path(os.getenv('E1162_TABLES', HERE))


def read_paths():
    panels=[]
    for fit in range(113101,113109):
        with np.load(ROOT/f'e1137/fit_{fit}.npz') as data:
            np.testing.assert_array_equal(data['world'], WORLDS)
            assert data['fit']==fit
            if panels:
                np.testing.assert_array_equal(days,data['day'])
            days=data['day']
            arm,q=data['arm'],data['setting']
            idx=[np.flatnonzero((arm==a)&(q==setting)).item()
                 for a,setting in zip(('B',*ARMS),(0,20,20,20))]
            trace=data['trace'][:,idx]
            panel=REF.metrics(trace).reshape(3,4,27,5,4).mean(axis=3)
            panels.append(panel)
    return days,np.stack(panels)


def bounds(values):
    return [*stats.summary(values),np.quantile(values[1:],.95)]


def analyze():
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    days,by_fit=read_paths()
    lock=json.loads((HERE.parent/'e1161/locked.json').read_text())
    p=np.array([lock[a]['partial'] for a in ARMS])
    weights=stats.weights(days)
    means=np.einsum('bd,wadm->bwam',weights,by_fit.mean(axis=0))
    endpoint=means[:,:,1:]-means[:,:,:1]
    endpoint[...,0]*=-100/means[:,:,0:1,0]
    partial=endpoint*p[None,None,:,None]
    common=endpoint[:,:,:2]*p[:2].min()
    neutral=[]
    results=[]
    pair_rows=[]
    flags={}
    superior=[]
    for w,world in enumerate(WORLDS):
        for k,metric in enumerate(('air_m3','mean_nh4','nh4_minutes','do_minutes')):
            neutral.append([world,metric,*bounds(means[:,w,0,k])])
        flags[world]={}
        for a,arm in enumerate(ARMS):
            v=partial[:,w,a]
            ok=bool(np.all(v[0,1:]<=stats.LIMIT+1e-12))
            flags[world][arm]=dict(saves_within_caps=ok and bool(np.quantile(v[1:,0],.025)>0),
                upper_within=bool(np.all(np.quantile(v[1:,1:],.95,axis=0)<=stats.LIMIT+1e-12)))
            for k,metric in enumerate(METRICS):
                results.append([world,arm,p[a],metric,*bounds(v[:,k])])
                if w:
                    pair_rows.append([world,arm+'_minus_recorded',metric,*bounds(v[:,k]-partial[:,0,a,k])])
        dif=common[:,w,0]-common[:,w,1]
        superior.append(bool(np.all(common[0,w,:,1:]<=stats.LIMIT+1e-12) and np.quantile(dif[1:,0],.025)>0))
        for k,metric in enumerate(METRICS):
            pair_rows.append([world,'F_minus_H_common',metric,*bounds(dif[:,k])])
    columns=['metric','point','lo','hi','draws','upper95']
    for name,rows,index in [('neutral',neutral,['world']),('operating',results,['world','arm','p']),
                            ('paired',pair_rows,['world','contrast'])]:
        pd.DataFrame(rows,columns=index+columns).to_csv(TABLES/f'{name}.csv',index=False)
    verdict={'worlds':flags,'F_transfers_both':all(flags[w]['F']['saves_within_caps'] for w in WORLDS[1:]),
             'F_over_H_in_all_worlds':all(superior)}
    (TABLES/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    np.savez_compressed(OUT/'daily.npz',day=days,world=WORLDS,arm=('B',*ARMS),by_fit=by_fit,p=p)


if __name__=='__main__':
    analyze()
