"""Evaluate four one-hour forecasts at all eligible development origins."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e35'))
from mapping import STATE, EXO, ZONES, monotone_constraints
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
TARGETS = {'DO3': 4, 'NH4': 0}


def fit_prior(days):
    table = pd.read_pickle(ROOT/'e139/main/prefix148/prepared/data.pkl')['data']
    inputs, changes, maxima = [], [], []
    for day in days:
        frame = table.loc[day]
        assert len(frame) == 96
        s, e, q = (frame[cols].to_numpy(float) for cols in (STATE, EXO, ZONES))
        inputs.append(features(s[:-1],e[:-1],q[:-1],np.vstack([q[:1],q[:-2]])))
        changes.append(np.diff(s,axis=0))
        maxima.append(s.max(0))
    x, y = np.vstack(inputs), np.vstack(changes)
    bank = []
    for j in range(5):
        model = HistGradientBoostingRegressor(max_iter=100, learning_rate=.08, max_leaf_nodes=15,
            min_samples_leaf=20, random_state=0, early_stopping=False, monotonic_cst=monotone_constraints(j))
        bank.append(model.fit(x,y[:,j]))
    return bank, np.maximum(1.,1.2*np.max(maxima,axis=0))


def path(bank, cap, initial, exo, air, previous):
    state = initial.copy()
    for h in range(4):
        current = air[:,h]
        x = features(state,exo[:,h],current,previous)
        state = np.clip(state + np.column_stack([model.predict(x) for model in bank]),0,cap)
        previous = current
    return state


def earlier_dates(allowed, first_day, count=68):
    previous = allowed[allowed < first_day]
    assert len(previous) >= count
    return previous[-count:]


METHODS = ('F','H','K','P')
T = np.arange(4,92)


def frozen_inputs(exo, air):
    """Extend origin measurements, advancing the deterministic calendar only."""
    known=np.repeat(exo[:,:1],4,axis=1)
    angle=np.arange(4)*2*np.pi/96
    sin,cos=exo[:,0,2:3],exo[:,0,3:4]
    known[:,:,2]=sin*np.cos(angle)+cos*np.sin(angle)
    known[:,:,3]=cos*np.cos(angle)-sin*np.sin(angle)
    return known,np.repeat(air[:,:1],4,axis=1)


def smoke():
    rng=np.random.default_rng(2)
    e=rng.normal(size=(2,4,9))
    q=rng.normal(size=(2,4,5))
    original=frozen_inputs(e,q)
    e[:,1:]+=100
    q[:,1:]-=10
    for left,right in zip(original,frozen_inputs(e,q)):
        np.testing.assert_equal(left,right)
    np.testing.assert_equal(original[0][:,0],e[:,0])


def daily_forecasts(model,s,e,q):
    k=T[:,None]+np.arange(4)
    air=q[k]
    external=e[k]
    prev=q[T-1]
    persisted=np.repeat(prev[:,None],4,axis=1)
    known,held_now=frozen_inputs(external,air)
    np.testing.assert_allclose(known[:,:,2:4],external[:,:,2:4],atol=1e-14)
    inputs=((external,air),(external,persisted),(known,held_now))
    pred=[path(*model,s[T],env,flow,prev) for env,flow in inputs]
    return np.stack([*pred,s[T]])


def summarize(out,pred,truth,high,dates):
    starts=np.random.default_rng(0).integers(45,size=(3000,15))
    draws=((starts[:,:,None]+np.arange(3))%45).reshape(-1,45)
    records=[]; daily=[]
    for j,target in enumerate(TARGETS):
        errors=np.abs(pred[:,:,:,j]-truth[None,:,:,j])
        for group,mask in [('all',np.ones_like(high[:,:,j])),('high',high[:,:,j]),('low',~high[:,:,j])]:
            counts=mask.sum(1)
            totals=(errors*mask[None]).sum(2)
            for i,date in enumerate(dates):
                daily.append((target,group,date,counts[i],*totals[:,i]))
            names=(*METHODS,'F-P','K-P','F-H')
            for name in names:
                values=totals[METHODS.index(name[0])]
                if '-' in name:
                    values=values-totals[METHODS.index(name[2])]
                den=counts[draws].sum(1)
                valid=den>0
                samples=values[draws][valid].sum(1)/den[valid]
                interval=np.quantile(samples,[.025,.975]) if len(samples) else [np.nan]*2
                point=values.sum()/counts.sum() if counts.sum() else np.nan
                records.append((target,group,name,counts.sum(),point,*interval,valid.sum()))
    pd.DataFrame(daily,columns=['target','group','day','n',*METHODS]).to_csv(out/'daily_sums.csv',index=False)
    report=pd.DataFrame(records,columns=['target','group','metric','n','estimate','lo','hi','valid'])
    report.to_csv(out/'intervals.csv',index=False)
    print(report[report.metric.str.contains('-')].to_string(index=False))


def run(out):
    src=np.load(ROOT/'e1287/inputs.npz')
    order=src['days'].argsort()
    dates,s,e,q=(src[key][order] for key in ('days','state','exo','zone'))
    allowed=np.sort(np.load(ROOT/'e1260/locked.npz')['days'])
    np.testing.assert_equal(dates,allowed[68:])
    ref=pd.read_csv(ROOT/'e1371/training.csv')
    table=pd.read_pickle(ROOT/'e139/main/prefix148/prepared/data.pkl')['data']
    cols=list(TARGETS.values())
    out.mkdir(exist_ok=False)
    preds=[]; flags=[]; cuts=[]; sources=[]
    for group,first in enumerate(dates[::2]):
        prior=earlier_dates(allowed,first)
        if group in ref.pair.values:
            np.testing.assert_equal(prior,ref.loc[ref.pair==group,'train'])
            source=ROOT/f'e1371/model{group}.joblib'
        elif group==0:
            np.testing.assert_equal(prior,allowed[:68])
            source=ROOT/'e1370/models.joblib'
        else:
            source=out/f'model{group}.joblib'
            joblib.dump(fit_prior(prior),source)
        model=joblib.load(source)
        levels=np.stack([table.loc[day,['do3','nh4']].to_numpy() for day in prior])
        cut=np.quantile(abs(levels[:,T]-levels[:,T-4]),.75,axis=(0,1))
        cuts.append(cut)
        sources.append((group,first,prior[0],prior[-1],str(source)))
        for d in range(2*group,min(2*group+2,len(dates))):
            preds.append(daily_forecasts(model,s[d],e[d],q[d])[:,:,cols])
            flags.append(abs(s[d,T][:,cols]-s[d,T-4][:,cols])>cut)
    pred=np.stack(preds,axis=1)
    truth=s[:,T+4][:,:,cols]
    high=np.stack(flags)
    np.savez_compressed(out/'origins.npz',dates=dates,t=T,methods=METHODS,targets=list(TARGETS),truth=truth,pred=pred,high=high,cuts=cuts)
    pd.DataFrame(sources,columns=['group','first','train_first','train_last','model']).to_csv(out/'models.csv',index=False)
    summarize(out,pred,truth,high,dates)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--out',type=Path,default=ROOT/'e1372')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
