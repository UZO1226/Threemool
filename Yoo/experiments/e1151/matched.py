import importlib.util
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from blend import HERE, RAW, ROOT, QS, FITS, PERIODS, base

spec=importlib.util.spec_from_file_location('budget_stats',HERE.parent/'e1121/report.py')
stats=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
ARMS=('N','F','H','L')
BUDGETS=(1.,1.5)
TABLES=Path(os.getenv('E1151_TABLES',HERE))


def load_period(period):
    fits=[]
    for fit in FITS:
        with np.load(ROOT/f'e1139/{period}_{fit}.npz') as z,np.load(RAW/f'{period}_{fit}.npz') as new:
            dates=z['day']
            np.testing.assert_array_equal(dates,new['day'])
            assert z['digest'].item()==new['digest'].item()
            ids=[np.flatnonzero(z['arm']=='B').item()]
            ids.extend(np.flatnonzero((z['arm']==arm)&(z['setting']==q)).item()
                       for arm in ARMS[:-1] for q in QS)
            archived=base.REF.metrics(z['trace'][ids])
            metrics=np.concatenate([archived,new['metrics']])
            fits.append(metrics.reshape(len(metrics),27,5,4).mean(2))
    return dates,np.mean(fits,axis=0)


def date_means(dates,panel,rng):
    offset=(dates.astype('datetime64[D]')-np.datetime64(dates[0])).astype(int)
    length=offset[-1]+1
    starts=rng.integers(length,size=(399,(length+3)//4,1))
    blocks=((starts+np.arange(4))%length).reshape(399,-1)[:,:length]
    counts=np.array([np.bincount(b,minlength=length)[offset] for b in blocks])
    weights=np.vstack([np.ones(len(dates))/len(dates),counts/counts.sum(1,keepdims=True)])
    return np.einsum('bd,rdk->brk',weights,panel)


def summarize():
    rng=np.random.default_rng(1121)
    periods=[date_means(*load_period(p),rng) for p in PERIODS]
    matched=[]
    gains=[]
    settings=[]
    verdict={}
    for name,raw in zip(('equal_periods',*PERIODS),[np.mean(periods,axis=0),*periods]):
        change=raw-raw[:,:1]
        change[:,:,0]*=-100/raw[:,0:1,0]
        by_arm={}
        for i,arm in enumerate(ARMS):
            curve=change[:,1+5*i:6+5*i]
            for q,row in zip(QS,curve[0]):
                settings.append([name,arm,q,*row])
            for b in BUDGETS:
                val=stats.crossing(curve,b)
                by_arm[arm,b]=val
                for k,metric in enumerate(stats.METRICS):
                    matched.append([name,arm,b,metric,*stats.summary(val[:,k])])
        for b in BUDGETS:
            for arm in ARMS[:-1]:
                delta=by_arm[arm,b]-by_arm['L',b]
                summary=[stats.summary(delta[:,k]) for k in range(1,4)]
                for metric,s in zip(stats.METRICS[1:],summary):
                    gains.append([name,arm+'-L',b,metric,*s])
                if name=='equal_periods' and arm=='N':
                    reached=all(np.isfinite(s[0]) and s[3]==399 for s in summary)
                    verdict[str(b)]={'complete':bool(reached),'mean_NH':bool(summary[0][1]>0) if reached else None,
                                     'minutes_NH':bool(summary[1][1]>0) if reached else None,
                                     'DO_nonworse':bool(summary[2][1]>=0) if reached else None}
    cells=list(verdict.values())
    reached=all(c['complete'] for c in cells)
    verdict['NH_gate']=all(c['mean_NH'] and c['minutes_NH'] for c in cells) if reached else None
    verdict['joint_gate']=verdict['NH_gate'] and all(c['DO_nonworse'] for c in cells) if reached else None
    TABLES.mkdir(exist_ok=True,parents=True)
    cols=['period','contrast','budget','metric','point','lo','hi','valid']
    pd.DataFrame(gains,columns=cols).to_csv(TABLES/'contrasts.csv',index=False)
    pd.DataFrame(matched,columns=[cols[0],'arm',*cols[2:]]).to_csv(TABLES/'matched.csv',index=False)
    pd.DataFrame(settings,columns=['period','arm','q',*stats.METRICS]).to_csv(TABLES/'settings.csv',index=False)
    (TABLES/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict,flush=True)


if __name__=='__main__':
    summarize()
