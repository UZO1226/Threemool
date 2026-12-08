"""Compare DO estimators trained with full, direct, and cyclic zone features."""
import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'e30'))
from surrogate_dw import features

ROOT=Path('/home/jio/fcsrl_src/results')
OUT=Path(os.getenv('E1326_OUT',ROOT/'e1326'))
MODES=('full','local','cyclic')
COMMANDS=('logged','uniform','keep5')
ZONES={'local':(2,3,4),'cyclic':(3,4,2)}


def columns(zone):
    return [*range(14),14+zone,19+zone]


def fit_do(x, changes, bank, mode):
    fitted=[]
    for j,zone in enumerate(ZONES[mode]):
        model=clone(bank[j+2]).set_params(monotonic_cst=[0]*14+[1,1])
        fitted.append(model.fit(x[:,columns(zone)],changes[:,j+2]))
    return fitted


def rollout(bank, mode, hi, initial, env, air, previous):
    state=initial
    steps=[]
    for h in range(4):
        x=features(state,env[:,h],air[:,h],previous)
        delta=[]
        for j,model in enumerate(bank):
            inputs=x if mode=='full' or j<2 else x[:,columns(ZONES[mode][j-2])]
            delta.append(model.predict(inputs))
        state=np.clip(state+np.column_stack(delta),0,hi)
        steps.append(state)
        previous=air[:,h]
    return np.stack(steps,axis=1)


def summarize(paths,truth,initial,dates):
    forecast=[]; effects=[]; signs=[]
    for i,date in enumerate(dates):
        y=truth[i,:,-1]; now=initial[i]
        for m,mode in enumerate((*MODES,'persistence')):
            predicted=now if mode=='persistence' else paths[m,0,i,:,-1]
            forecast.append((date,i//9,mode,np.mean(abs(predicted[:,4]-y[:,4])),
                             np.mean(abs(predicted[:,2:].max(1)-y[:,2:].max(1)))))
        for m,mode in enumerate(MODES):
            for c,b in ((1,0),(2,0),(2,1)):
                left,right=paths[m,c,i],paths[m,b,i]
                nleft,nright=left[...,0],right[...,0]
                dleft,dright=left[...,2:].max(-1),right[...,2:].max(-1)
                effects.append((date,i//9,mode,COMMANDS[c],COMMANDS[b],
                                15*((nleft>4).sum()-(nright>4).sum())/89,
                                15*((dleft>2).sum()-(dright>2).sum())/89,
                                (nleft[:,-1]-nright[:,-1]).mean(),(dleft[:,-1]-dright[:,-1]).mean(),
                                (left[:,-1,4]-right[:,-1,4]).mean()))
                for h in (0,3):
                    v=left[:,h,4]-right[:,h,4]
                    signs.append((date,mode,COMMANDS[c],COMMANDS[b],h+1,(v>0).sum(),(v<0).sum(),(v==0).sum()))
    scores=pd.DataFrame(forecast,columns='date fold mode do3_mae max_do_mae'.split())
    effects=pd.DataFrame(effects,columns='date fold mode command baseline nh4_minutes do_minutes nh4_change max_do_change do3_change'.split())
    scores.to_csv(OUT/'forecast.csv',index=False)
    effects.to_csv(OUT/'effects.csv',index=False)
    pd.DataFrame(signs,columns='date mode command baseline step up down equal'.split()).to_csv(OUT/'signs.csv',index=False)
    starts=np.random.default_rng(0).integers(0,9,(3000,3,3))
    draws=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(3000,27)
    rows=[]
    def add(group,metric,arm,base,v):
        lo,hi=np.quantile(v[draws].mean(1),[.025,.975])
        rows.append((group,metric,arm,base,v.mean(),lo,hi))
    for metric in ('do3_mae','max_do_mae'):
        table=scores.pivot(index='date',columns='mode',values=metric)
        for base in ('full','cyclic','persistence'):
            add('forecast',metric,'local',base,(table.local-table[base]).values)
    for (mode,cmd,base),group in effects.groupby(['mode','command','baseline']):
        for metric in ('nh4_minutes','do_minutes'):
            add(mode,metric,cmd,base,group.sort_values('date')[metric].values)
    table=pd.DataFrame(rows,columns='group metric arm baseline mean lo hi'.split())
    table.to_csv(OUT/'intervals.csv',index=False)
    print(table.to_string(index=False))


def run():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()): raise FileExistsError(OUT)
    with np.load(ROOT/'e1287/inputs.npz') as z:
        order=z['days'].argsort()
        dates,state,exo,zone=[z[k][order] for k in ('days','state','exo','zone')]
    packs=[];ys=[];anchors=[];test_dates=[]
    for fold in range(3):
        start=18+9*fold
        train=np.arange(1,start-2)
        test=np.arange(start,start+9)
        old=np.load(ROOT/f'e1325/fold{fold}.npz')
        np.testing.assert_array_equal(dates[test],old['dates'])
        original,hi=joblib.load(ROOT/f'e1322/models{fold}.joblib')
        full=original[1]
        flat=lambda a:a.reshape(-1,a.shape[-1])
        prior=zone[train][:,np.maximum(np.arange(95)-1,0)]
        x=features(flat(state[train,:95]),flat(exo[train,:95]),flat(zone[train,:95]),flat(prior))
        changes=flat(np.diff(state[train],axis=1))
        fitted={m:fit_do(x,changes,full,m) for m in ZONES}
        joblib.dump(fitted,OUT/f'models{fold}.joblib')
        d=np.repeat(test,89);t=np.tile(np.arange(3,92),9);k=t[:,None]+np.arange(4)
        y=state[d[:,None],k+1].reshape(9,89,4,5)
        banks=[full,*[full[:2]+fitted[m] for m in ('local','cyclic')]]
        paths=np.stack([np.stack([rollout(bank,mode,hi,state[d,t],exo[d[:,None],k],air.reshape(-1,4,5),zone[d,t-1]).reshape(9,89,4,5)
                                  for air in old['air']]) for mode,bank in zip(MODES,banks)])
        np.testing.assert_array_equal(paths[0],old['paths'][:,0])
        assert (paths[1:,1,:,:,0,2:]<=paths[1:,0,:,:,0,2:]+1e-12).all()
        np.testing.assert_array_equal(paths[1,2,:,:,0,4],paths[1,0,:,:,0,4])
        np.savez_compressed(OUT/f'fold{fold}.npz',paths=paths,truth=y,train=dates[train],test=dates[test],modes=MODES,commands=COMMANDS)
        packs.append(paths);ys.append(y);anchors.append(state[d,t].reshape(9,89,5));test_dates.extend(dates[test])
    summarize(np.concatenate(packs,axis=2),np.concatenate(ys),np.concatenate(anchors),test_dates)


def smoke():
    rng=np.random.default_rng(23)
    x=rng.normal(size=(300,24))
    y=np.column_stack([x[:,0],x[:,1],*[x[:,14+k]+x[:,19+k] for k in (2,3,4)]])
    bank=[HistGradientBoostingRegressor(max_iter=12,min_samples_leaf=3,random_state=0)]*5
    for mode,zones in ZONES.items():
        for model,zone in zip(fit_do(x,y,bank,mode),zones):
            cols=columns(zone)
            assert cols[-2:]==[14+zone,19+zone]
            altered=x.copy();altered[:,14+(zone+1)%5]+=1
            np.testing.assert_array_equal(model.predict(x[:,cols]),model.predict(altered[:,cols]))
            altered[:,14+zone]-=1
            assert (model.predict(altered[:,cols])<=model.predict(x[:,cols])+1e-12).all()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    smoke() if parser.parse_args().smoke else run()
