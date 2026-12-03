"""Rebuild transition features from timed source rows and check every reported MAE."""
import csv
import pickle
from bisect import bisect_right
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from recover import ARMS, METHODS, OUT, PREP, RAW, TABLES, TIMES, old


def verify():
    with np.load(OUT/'sensors.npz') as z:
        days = z['days']
        estimates, features, deltas, stamps = [z[k] for k in ('estimates','features','delta','asof')]
    selected = set(days)
    online = {}
    with (RAW/'train_val_test_online_dataset.csv').open() as f:
        for i,row in enumerate(csv.DictReader(f,delimiter='\t')):
            ts = datetime.fromisoformat(row['DATETIME'])
            if i==0:
                origin = ts
            if ts.date().isoformat()>days[-1]:
                break
            if ts.date().isoformat() in selected:
                online[ts] = row
    inflow = {}
    with (RAW/'train_val_test_dynamic_influent.csv').open() as f:
        reader = csv.DictReader(f,delimiter='\t')
        next(reader)
        for row in reader:
            key = float(row['Time'])
            if key>stamps.max():
                break
            inflow[key] = [float(row[k]) for k in ('S_NH','S_ND','X_ND','S_S','X_S')]
    keys = sorted(inflow)
    def get(row,columns):
        return [float(row[k]) for k in columns]
    states = ['NH4','NO3','DO_1','DO_2','DO_3']
    zones = [f'Q_air_{j}' for j in range(1,6)]
    for i,day in enumerate(days):
        start = datetime.fromisoformat(str(day))+timedelta(minutes=12)
        for j,t in enumerate(TIMES):
            now = start+timedelta(minutes=int(t)*15)
            last = now-timedelta(minutes=15)
            older = last-timedelta(minutes=15)
            stamp = keys[bisect_right(keys,(last-origin).total_seconds()/86400)-1]
            assert stamp==stamps[i,j]
            hours = last.hour+last.minute/60
            x = (get(online[last],states+['Q_inf','Temp'])+
                 [np.sin(hours*np.pi/12),np.cos(hours*np.pi/12)]+inflow[stamp]+
                 list(np.array(get(online[last],zones))/1000)+list(np.array(get(online[older],zones))/1000))
            np.testing.assert_allclose(features[i,j],x,rtol=0,atol=1e-10)
            prev = float(online[last]['NH4'])
            trend = np.clip(2*prev-float(online[older]['NH4']),0,10)
            np.testing.assert_allclose(estimates[[0,1,3],i,j],[prev,trend,float(online[now]['NH4'])],atol=1e-12)
    with (PREP/'surrogate.pkl').open('rb') as f:
        model = pickle.load(f)
    for day in (0,16,32):
        preds = [m[0].predict(features[day]) for m in model['models']]
        np.testing.assert_allclose(deltas[:,day],preds)
    np.testing.assert_allclose(estimates[2],np.clip(estimates[0]+deltas.mean(0),0,model['hi'][0]))
    scopes = [np.arange(16),np.arange(16,33)]
    sensor = pd.read_csv(TABLES/'sensor.csv').set_index(['period','method'])
    policy = pd.read_csv(TABLES/'commands.csv').set_index(['arm','seed','period','method'])
    wins = {arm:[] for arm in ARMS}
    for arm in ARMS:
        for seed in range(8):
            with np.load(OUT/f'{arm}_{seed}.npz') as data:
                q = data['commands']
            paired = []
            for period,idx in zip(('early','late'),scopes):
                errors = abs(q[:3,idx]-q[3,idx]).mean(axis=(1,2))
                paired.append(errors[2]<min(errors[:2]))
                for k,m in enumerate(METHODS[:3]):
                    np.testing.assert_allclose(policy.loc[(arm,seed,period,m),'mae'],errors[k])
                    np.testing.assert_allclose(sensor.loc[(period,m),'mae'],
                                               abs(estimates[k,idx]-estimates[3,idx]).mean())
            wins[arm].append(all(paired))
    print('Raw times, 2937 transition inputs and targets, model aggregation, two reference actions and result tables checked.')
    print('Paired wins over both controls in both periods:',{a:sum(v) for a,v in wins.items()})


if __name__=='__main__':
    verify()
