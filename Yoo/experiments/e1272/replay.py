"""Compare measured NH4 after a recorded airflow peak with two frozen input replays."""
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'e1258'))
from paths import dates, experiment

root = experiment.root
out = Path(os.getenv('E1272_OUT', root/'e1272'))
source = Path('/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv')


def prominence(left, peak, right):
    return np.maximum(0, np.minimum(peak-left, peak-right))


def observations(days, records):
    zones = np.stack([records[d]['zone'] for d in days])
    states = np.stack([records[d]['state'] for d in days])
    exo = np.stack([records[d]['exo'] for d in days])
    wanted = {str(d) for d in days}
    chunks = []
    for chunk in pd.read_csv(source, sep='\t', chunksize=96*7):
        chunks.append(chunk[chunk.DATETIME.str[:10].isin(wanted)])
        if chunk.DATETIME.iloc[-1][:10] > days[-1]:
            break
    frame = pd.concat(chunks).set_index('DATETIME')
    for i, day in enumerate(days):
        g = frame.loc[frame.index.str.startswith(day)]
        expected = pd.date_range(day+' 00:12', periods=96, freq='15min')
        np.testing.assert_array_equal(pd.to_datetime(g.index), expected)
        np.testing.assert_allclose(zones[i], g[[f'Q_air_{j}' for j in range(1,6)]], rtol=0, atol=1e-9)
        np.testing.assert_allclose(states[i], g[['NH4','NO3','DO_1','DO_2','DO_3']], rtol=0, atol=1e-9)
    return zones, states, exo


def roll(dyn, starts, zones, states, exo, masked):
    row = np.arange(len(starts))
    members = np.tile(np.arange(5), len(row))
    state = np.repeat(states[row,starts], 5, axis=0)
    previous = zones[row, starts-1]
    path = []
    for k in range(12):
        t = starts+k
        zone = zones[row,t]
        if k==0 and masked:
            zone = (zones[row,t-1]+zones[row,t+1])/2
        state = dyn.step(state, np.repeat(exo[row,t],5,axis=0), np.repeat(zone,5,axis=0),
                         np.repeat(previous,5,axis=0), members)
        path.append(state[:,0].reshape(len(row),5))
        previous = zone
    return np.stack(path,axis=-1)


def main(smoke):
    days = np.array(dates()[0][23:])
    with np.load(root/'e1260/locked.npz') as z:
        np.testing.assert_array_equal(days, z['days'][23:])
        blocks = z['blocks'][23:]
    if smoke:
        days, blocks = days[:2], blocks[:2]
    _, records = experiment.load_development(None)
    zones, states, exo = observations(days, records)
    air = zones.sum(-1)
    peaks = prominence(air[:,:83], air[:,1:84], air[:,2:85])
    starts = 1+peaks.argmax(1)
    levels = peaks.max(1)
    row = np.arange(len(days))
    truth = states[row[:,None], starts[:,None]+np.arange(13), 0]
    np.testing.assert_array_equal(prominence(np.array([4,1]),np.array([3,7]),np.array([2,2])),[0,5])
    if not smoke:
        out.mkdir(parents=True, exist_ok=False)
    for world, model in experiment.WORLDS.items():
        dyn = experiment.fast.FastDynamics(model)
        recorded, masked = [roll(dyn,starts,zones,states,exo,flag) for flag in (False,True)]
        # Compare with the ordinary single-member transition at every step of both schedules.
        slow = experiment.fast.Dynamics(model)
        t = starts[0]
        for remove, batch in [(False,recorded),(True,masked)]:
            state, prev = states[0,t:t+1], zones[0,t-1:t]
            for k in range(12):
                a = zones[0,t+k:t+k+1]
                if remove and k==0:
                    a = (prev+zones[0,t+1:t+2])/2
                state = slow.step(state,exo[0,t+k:t+k+1],a,prev,np.array([0]))
                np.testing.assert_allclose(state[0,0],batch[0,0,k],atol=1e-10,rtol=0)
                prev = a
        assert np.isfinite([recorded,masked]).all()
        if not smoke:
            with (out/f'{world}.npz').open('xb') as f:
                np.savez_compressed(f,days=days,blocks=blocks,starts=starts,levels=levels,air=air,
                                    truth=truth,recorded=recorded,masked=masked)
        print(world,len(days),'dates, measured inputs and single-member replays verified',flush=True)


if __name__=='__main__':
    main(sys.argv[1:]==['smoke'])
