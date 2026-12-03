"""Maximum interpolated air saving on measured segments subject to all three bounds."""
import importlib.util
import json
import numpy as np
import pandas as pd
from cross_blend import ROOT, RAW, HERE, TABLES, FITS, QS, forecast

spec=importlib.util.spec_from_file_location('calendar_stats',HERE.parent/'e1121/report.py')
stats=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
ARMS=('N','P','L')


def capacity(curves):
    # Each interval is parameterized by a fraction between its two endpoints.
    points=np.concatenate([np.zeros((len(curves),1,4)),curves],axis=1)
    best=np.zeros(len(curves))
    for start,end in zip(points.transpose(1,0,2)[:-1],points.transpose(1,0,2)[1:]):
        change=end-start
        lower=np.zeros(len(curves))
        upper=np.ones(len(curves))
        for k,limit in enumerate(stats.LIMIT,1):
            diff=change[:,k]
            t=np.divide(limit-start[:,k],diff,out=np.zeros(len(diff)),where=diff!=0)
            lower=np.where(diff<0,np.maximum(lower,t),lower)
            upper=np.where(diff>0,np.minimum(upper,t),upper)
            upper=np.where((diff==0)&(start[:,k]>limit),-1.,upper)
        t=np.where(change[:,0]>=0,upper,lower)
        best=np.maximum(best,np.where(lower<=upper,start[:,0]+t*change[:,0],0.))
    return best


def collect():
    fits=[]
    for fit in FITS:
        folds=[]
        with np.load(ROOT/f'e1144/controls_{fit}.npz') as z:
            controls=z['curves']
            days=z['day']
        for fold in range(3):
            ordered,_,_,held=forecast.split(fold)
            np.testing.assert_array_equal(days,ordered)
            panels=[controls[fold][:,held].mean(2)]
            for path in (ROOT/f'e1145/eval_{fit}_{fold}_persist.npz',RAW/f'eval_{fit}_{fold}.npz'):
                with np.load(path) as z:
                    np.testing.assert_array_equal(z['day'],days[held])
                    panels.append(z['metrics'].reshape(5,27,5,4).mean(2))
            folds.append(np.concatenate(panels))
        fits.append(np.concatenate(folds,axis=1))
    return days,np.mean(fits,axis=0)


def summarize():
    days,panel=collect()
    rows=[]
    comparisons=[]
    for group,idx in [('all',np.arange(81)),*[(str(i+1),v) for i,v in enumerate(np.array_split(np.arange(81),3))]]:
        v=np.einsum('bd,adk->bak',stats.weights(days[idx]),panel[:,idx])
        change=v-v[:,:1]
        change[:,:,0]*=-100/v[:,0:1,0]
        caps={}
        at={}
        for i,arm in enumerate(ARMS):
            curve=change[:,1+5*i:6+5*i]
            caps[arm]=capacity(curve)
            rows.append([group,arm,*stats.summary(caps[arm])])
            for b in (1.,1.5):
                at[arm,b]=stats.crossing(curve,b)
        for ref in ('N','P'):
            val=stats.summary(caps['L']-caps[ref])
            rows.append([group,'L-'+ref,*val])
            if group=='all' and ref=='N':
                verdict=dict(point=float(val[0]),lower=float(val[1]),upper=float(val[2]),passed=bool(val[0]>0 and val[1]>0))
            for b in (1.,1.5):
                delta=at[ref,b]-at['L',b]
                for k,m in enumerate(stats.METRICS[1:],1):
                    comparisons.append([group,ref+'-L',b,m,*stats.summary(delta[:,k])])
    TABLES.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows,columns=['block','arm','point','lo','hi','valid']).to_csv(TABLES/'capacity.csv',index=False)
    pd.DataFrame(comparisons,columns=['block','contrast','budget','metric','point','lo','hi','valid']).to_csv(TABLES/'matched.csv',index=False)
    (TABLES/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    print(verdict,flush=True)


if __name__=='__main__':
    summarize()
