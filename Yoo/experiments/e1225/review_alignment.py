"""Recompute review diagnostics from saved per-checkpoint features and plant inputs."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
HERE = Path(__file__).resolve().parent


def centered(values):
    x = values.reshape(-1, values.shape[-1]).astype(float)
    return x - x.mean(axis=0)


def similarity(x, y):
    return np.sum((x.T @ y)**2) / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y))


def main():
    with np.load(ROOT/'e1212/v11_observations.npz') as data:
        dates = data['days']
        observations = data['real'].reshape(33,5,95,13)[:,0,1:93]
    rows, cross = [], []
    for period, part in [('early',slice(16)), ('late',slice(16,None))]:
        obs = centered(observations[part])
        scale = obs.std(axis=0)
        inputs = obs / np.where(scale > 0, scale, 1)
        features = {}
        for arm, seed in product(('full','frozen'), range(8)):
            with np.load(ROOT/f'e1225/{arm}_{seed}.npz') as source:
                np.testing.assert_array_equal(dates,source['days'])
                x = centered(source['native'][part])
            features[arm,seed] = x
            eig = np.linalg.eigvalsh(x.T @ x)
            rows.append((period,arm,seed,eig.sum()**2/(eig@eig),eig[-1]/eig.sum(),
                         similarity(x,obs[:,0:1]),similarity(x,inputs)))
        for a,b in product(range(8), repeat=2):
            cross.append((period,a,b,a==b,similarity(features['full',a],features['frozen',b])))
    metrics = pd.DataFrame(rows,columns='period arm seed dimension top nh4 obs'.split())
    pairs = pd.DataFrame(cross,columns='period full_seed frozen_seed same cka'.split())
    metrics.to_csv(HERE/'review_alignment.csv',index=False)
    pairs.to_csv(HERE/'review_between.csv',index=False)
    print(metrics.groupby(['period','arm']).mean().round(4))
    print(pairs.groupby(['period','same']).cka.agg(['median','count']).round(4))


if __name__ == '__main__':
    main()
