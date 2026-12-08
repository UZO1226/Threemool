"""Check model calibration on fixed pairs of observed airflow reductions and holds."""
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
KEYS = ['pair', 'cut_day', 'stable_day', 'slot']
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


def metrics(values):
    # Last two dimensions are date pairs, then observed/factual/held contrasts.
    obs, fact, held = np.moveaxis(values,-1,0)
    xc = fact-fact.mean(-1,keepdims=True)
    yc = obs-obs.mean(-1,keepdims=True)
    den = (xc**2).sum(-1)
    slope = np.divide((xc*yc).sum(-1),den,out=np.full(den.shape,np.nan),where=den>0)
    bias = obs.mean(-1)-slope*fact.mean(-1)
    mae = np.abs(fact-obs).mean(-1)
    return np.stack([slope,bias,mae,mae-np.abs(held-obs).mean(-1),mae-np.abs(obs).mean(-1)],axis=-1)


def smoke():
    vals=np.array([[3.,1.,1.],[5.,2.,2.],[7.,3.,3.]])
    np.testing.assert_allclose(metrics(vals)[:2],[2,1])
    assert metrics(vals)[3]==0 and np.isnan(metrics(np.ones((2,3)))[0])
    class Dose:
        def predict(self,x):
            return x[:,14]+x[:,19]
    air=np.ones((2,4,5))*1000
    pred=path([Dose()]*5,np.ones(5)*10,np.zeros((2,5)),np.zeros((2,4,9)),air,air[:,0])
    np.testing.assert_equal(pred,8.)
    np.testing.assert_equal(pred,path([Dose()]*5,np.ones(5)*10,np.zeros((2,5)),np.zeros((2,4,9)),
                                     np.repeat(air[:,:1],4,axis=1),air[:,0]))


def run(out):
    windows=pd.read_csv(ROOT/'e1294/windows.csv',usecols=KEYS)[KEYS]
    assert len(windows)==20 and windows.pair.nunique()==15
    src=np.load(ROOT/'e1287/inputs.npz')
    days=src['days']
    prior=np.sort(np.load(ROOT/'e1260/locked.npz')['days'])[:68]
    assert len(set(prior))==68 and prior[-1]<min(days)
    assert set(windows.cut_day)|set(windows.stable_day) <= set(days)
    out.mkdir(exist_ok=False)
    bank,cap=fit_prior(prior)
    joblib.dump((bank,cap),out/'models.joblib')
    slot=windows.slot.to_numpy()
    offset=slot[:,None]+np.arange(4)
    rows=[]
    for side in ('cut','stable'):
        ids=pd.Index(days).get_indexer(windows[side+'_day'])
        assert ids.min()>=0
        s,q,e=(src[key][ids] for key in ('state','zone','exo'))
        index=np.arange(len(ids))
        init=s[index,slot]
        air=q[index[:,None],offset]
        prev=q[index,slot-1]
        exo=e[index[:,None],offset]
        factual=path(bank,cap,init,exo,air,prev)
        held=path(bank,cap,init,exo,np.repeat(prev[:,None],4,axis=1),prev)
        true=s[index,slot+4]
        np.savez_compressed(out/f'{side}.npz',initial=init,observed=true,factual=factual,held=held,prior=prior)
        for name,j in TARGETS.items():
            rows.append(windows.assign(side=side,target=name,observed=true[:,j]-init[:,j],
                                       factual=factual[:,j]-init[:,j],held=held[:,j]-init[:,j],
                                       air_m3=air.sum(axis=(1,2))*.25))
    sides=pd.concat(rows).set_index(KEYS+['target','side'])
    diff=sides.xs('cut',level='side')-sides.xs('stable',level='side')
    diff.to_csv(out/'windows.csv')
    pairs=diff.groupby(['target','pair']).mean()
    pairs.to_csv(out/'pairs.csv')
    results=[]
    draws=np.random.default_rng(0).integers(15,size=(3000,15))
    for target in TARGETS:
        values=pairs.loc[target,['observed','factual','held']].to_numpy()
        point=metrics(values)
        boot=metrics(values[draws])
        loo=np.stack([metrics(np.delete(values,i,axis=0)) for i in range(len(values))])
        for j,name in enumerate(('slope','intercept','MAE','MAE-held','MAE-zero')):
            valid=np.isfinite(boot[:,j])
            ci=np.quantile(boot[valid,j],[.025,.975]) if valid.any() else [np.nan,np.nan]
            results.append((target,name,point[j],*ci,valid.sum(),np.nanmin(loo[:,j]),np.nanmax(loo[:,j])))
    report=pd.DataFrame(results,columns=['target','measure','estimate','lo','hi','valid','loo_min','loo_max'])
    report.to_csv(out/'intervals.csv',index=False)
    print(report.to_string(index=False))
    print('Mean paired air volume difference (m3)',pairs.loc['NH4','air_m3'].mean())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1370')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
