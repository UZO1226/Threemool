"""Evaluate one-step NH4 delay correction on recorded DARROW transitions."""
import csv
import json
import os
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e1226'))
from readout import ARMS, TIMES, air, observations, old

OUT = Path(os.getenv('E1227_OUT',old.root/'e1227'))
TABLES = Path(os.getenv('E1227_TABLES',HERE))
PREP = old.WORLDS['past148']
RAW = Path('/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process')
METHODS = ('held','trend','model','measured')
PERIODS = [('early',slice(16)),('late',slice(16,None))]


def asof_features(days, steps):
    with (RAW/'train_val_test_online_dataset.csv').open() as f:
        origin = pd.Timestamp(next(csv.DictReader(f,delimiter='\t'))['DATETIME'])
    midnight = pd.DatetimeIndex(days)+pd.Timedelta(minutes=12)
    grid = np.array((midnight-origin)/pd.Timedelta(days=1))[:,None]+steps[None,:]/96
    # Compute the time from integer 15-minute grid indices to preserve exact ties.
    grid = np.rint(grid*96)/96
    stamps, values = [], []
    with (RAW/'train_val_test_dynamic_influent.csv').open() as f:
        reader = csv.DictReader(f,delimiter='\t')
        next(reader)
        for row in reader:
            stamp = float(row['Time'])
            if stamp > grid.max():
                break
            stamps.append(stamp)
            values.append([float(row[k]) for k in ('S_NH','S_ND','X_ND','S_S','X_S')])
    stamps = np.array(stamps)
    idx = np.searchsorted(stamps,grid,side='right')-1
    assert idx.min()>=0 and np.all(np.diff(stamps)>0)
    assert np.all(grid>=stamps[idx]) and np.max(grid-stamps[idx]) < 1/48
    return np.array(values)[idx],grid,stamps[idx]


def predictors(days):
    manifest = json.loads((PREP/'manifest.json').read_text())
    assert len(manifest['train'])==148 and max(manifest['train'])<min(days)
    _,records = old.load_development(None)
    def collect(key, step):
        return np.stack([records[d][key][step] for d in days])
    t = TIMES-1
    previous_state = collect('state',t)
    exo = collect('exo',t)
    exo[:,:,4:], grid, stamps = asof_features(days,t)
    x = np.concatenate([previous_state,exo,collect('zone',t)/1000,collect('zone',t-1)/1000],axis=2)
    with (PREP/'surrogate.pkl').open('rb') as f:
        dynamics = pickle.load(f)
    assert len(dynamics['models'])==5
    deltas = np.stack([member[0].predict(x.reshape(-1,24)).reshape(x.shape[:2])
                       for member in dynamics['models']])
    previous = previous_state[:,:,0]
    trend = np.clip(2*previous-collect('state',t-1)[:,:,0],0,10)
    model = np.clip(previous+deltas.mean(0),0,dynamics['hi'][0])
    truth = collect('state',TIMES)[:,:,0]
    estimates = np.stack((previous,trend,model,truth))
    np.savez_compressed(OUT/'sensors.npz',estimates=estimates,days=days,times=TIMES,
                        features=x,delta=deltas,asof=stamps,cutoff=grid,methods=METHODS)
    return estimates,collect('state',TIMES-4)[:,:,0]


def summary(days,estimates):
    rows = []
    for i,method in enumerate(METHODS[:3]):
        for label,part in PERIODS:
            error = np.abs(estimates[i,part]-estimates[3,part])
            rows.append((label,method,error.mean(),np.mean(error**2)**.5))
    sensor = pd.DataFrame(rows,columns=['period','method','mae','rmse'])
    sensor.to_csv(TABLES/'sensor.csv',index=False)
    rows = []
    for arm in ARMS:
        for seed in range(8):
            with np.load(OUT/f'{arm}_{seed}.npz') as source:
                np.testing.assert_array_equal(source['days'],days)
                q = source['commands']
            for label,part in PERIODS:
                for i,method in enumerate(METHODS[:3]):
                    rows.append((arm,seed,label,method,np.abs(q[i,part]-q[3,part]).mean()))
    commands = pd.DataFrame(rows,columns=['arm','seed','period','method','mae'])
    commands.to_csv(TABLES/'commands.csv',index=False)
    def better(table):
        return (table.model<table.held)&(table.model<table.trend)
    sg = better(sensor.pivot(index='period',columns='method',values='mae'))
    wg = better(commands.pivot(index=['arm','seed','period'],columns='method',values='mae'))
    pair = wg.groupby(['arm','seed']).all()
    print(sensor.round(5).to_string(index=False))
    print(commands.groupby(['period','arm','method']).mae.mean().unstack().round(2))
    print('sensor gates',sg.to_dict(),'paired command wins',pair.groupby('arm').sum().to_dict())
    print('primary',bool(sg.all() and pair.loc['full'].sum()>=7))


@torch.no_grad()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    days,held,actual = observations()
    estimates,four_ago = predictors(days)
    np.testing.assert_array_equal(actual[:,0],estimates[3].ravel().astype(np.float32))
    inputs = []
    for guess in estimates.astype(np.float32):
        obs = actual.copy()
        obs[:,0] = guess.ravel()
        obs[:,11] = obs[:,0]-held[:,0]
        obs[:,12] = obs[:,0]-four_ago.ravel().astype(np.float32)
        inputs.append(obs)
    np.testing.assert_array_equal(inputs[0],held)
    np.testing.assert_array_equal(inputs[-1],actual)
    for arm in ARMS:
        for seed in range(8):
            agent = old.load(arm,seed)
            q = np.stack([air(agent.act_det(obs)) for obs in inputs])
            assert np.isfinite(q).all() and q.min()>=0 and q.max()<=9000
            with np.load(old.root/f'e1226/{arm}_{seed}.npz') as baseline:
                for i,j in [(0,0),(3,1)]:
                    np.testing.assert_allclose(q[i],baseline['commands'][j,j],rtol=0,atol=.01)
            np.savez_compressed(OUT/f'{arm}_{seed}.npz',commands=q,days=days,methods=METHODS)
    summary(days,estimates)


if __name__=='__main__':
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    main()
