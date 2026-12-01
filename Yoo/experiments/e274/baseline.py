"""Cross-fit per-state residual return baselines on independent antithetic noise pairs."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e272"))
from score_samples import HistoricalStudy, PAIRS, SIGMA, WORLDS, features_from, publish, returns
from update import apply, best_step, gradients
from head import save_complete

METHODS = ("reference","state","weighted")


def design(study, obs):
    n, steps, d = obs.shape
    x = np.clip(study.agent.obs_normalizer(obs.reshape(-1,d)), -10,10).astype(float)
    t = np.tile(np.arange(steps)/100,n)
    return np.column_stack([x, x*x, t, t*t, t**3, np.ones(len(t))])


def moments(x, y, w):
    wx = w[:,None]*x
    return wx.T @ x, wx.T @ y, w.sum()


def fit(folds, held):
    train = [v for i,v in enumerate(folds) if i != held]
    gram, cross, mass = map(sum, zip(*train))
    assert mass > 0
    return np.linalg.solve(gram + mass*1e-5*np.eye(len(gram)), cross)


def toy():
    rng = np.random.default_rng(274)
    x, y, w = rng.normal(size=(4,9,3)), rng.normal(size=(4,9,2)), rng.random((4,9))
    folds = [moments(a,b,c) for a,b,c in zip(x,y,w)]
    coef = fit(folds,0)
    folds[0] = moments(x[0],y[0]+100, w[0]*1e4)
    np.testing.assert_array_equal(coef, fit(folds,0))
    xx, yy, ww = x[1:].reshape(-1,3), y[1:].reshape(-1,2), w[1:].ravel()
    lhs = np.vstack([np.sqrt(ww[:,None])*xx, np.eye(3)*np.sqrt(ww.sum()*1e-5)])
    rhs = np.vstack([np.sqrt(ww[:,None])*yy, np.zeros((3,2))])
    np.testing.assert_allclose(np.linalg.lstsq(lhs,rhs,rcond=None)[0], coef)


def per_world(study, source, center, basis, world):
    with np.load(source/f"{world}_baseline.npz") as f:
        matched = np.tile(returns(f["costs"]), (2,1,1))
        air = f["costs"][:,:,0].sum(axis=1).mean()
        expected_days, expected_members = np.tile(f["day"],2), np.tile(f["member"],2)
    batches, weights = [], {m:[] for m in METHODS[1:]}
    for i in range(PAIRS):
        with np.load(source/f"{world}_pair{i}.npz") as f:
            obs, noise = f["observations"], f["noise"]
            np.testing.assert_array_equal(f["day"], expected_days)
            np.testing.assert_array_equal(f["member"], expected_members)
            np.testing.assert_array_equal(noise[:60], -noise[60:])
            y = (returns(f["costs"])-matched).reshape(-1,3)
            truth = f["gradient"].mean(axis=0)
        x = design(study, obs)
        phi = features_from(study, obs, center, basis).reshape(len(x),-1)
        score = phi*noise.reshape(-1,1)/SIGMA
        for m, w in (("state", np.ones(len(x))), ("weighted", np.einsum("ij,ij->i",score,score))):
            weights[m].append(moments(x, y, w))
        batches.append((x,y,score,truth))
    samples, errors, coefficients = [], [], []
    for method in METHODS:
        parts, squared, fitted = [], [], []
        for i,(x,y,score,truth) in enumerate(batches):
            coef = np.zeros((x.shape[1],3)) if method=="reference" else fit(weights[method],i)
            residual = y-x @ coef
            g = residual.T @ score/120
            if method == "reference":
                np.testing.assert_allclose(g,truth,rtol=1e-8,atol=1e-6)
            parts.append(g)
            squared.append(np.mean(residual**2,axis=0))
            fitted.append(coef)
        samples.append(parts)
        errors.append(squared)
        coefficients.append(fitted)
    return np.array(samples), np.array(errors), np.array(coefficients), air


def prepare(seed, sample_out, out):
    folder = out/f"s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return prepare_locked(seed, sample_out, out, folder)


def prepare_locked(seed, sample_out, out, folder):
    source = sample_out/f"s{seed}"
    file = folder/"fit.npz"
    if not file.exists():
        study = HistoricalStudy(seed, out)
        with np.load(source/"basis.npz") as f:
            center, basis = f["center"], f["basis"]
        rows = [per_world(study,source,center,basis,w) for w in WORLDS]
        slopes, mse, fits, air = map(np.array, zip(*rows))
        publish(file, slopes=slopes, mse=mse, fits=fits, air=air)
    with np.load(file) as f:
        slopes, mse, air = f["slopes"], f["mse"], f["air"]
    assert slopes.shape == (2,3,4,3,65)
    rows, directions, estimates = [], {}, {}
    for index,method in enumerate(METHODS):
        samples = slopes[:,index]
        mean = samples.mean(axis=1)
        gain = -100*mean[:,0]/air[:,None]
        water = mean[:,1:].reshape(4,-1)
        if method == "reference":
            originals = gradients(source)
            for a,b in zip((gain,water),originals):
                np.testing.assert_allclose(a,b, atol=1e-7, rtol=1e-9)
        else:
            directions[method] = best_step(gain,water)
            estimates[method] = gain,water
        spread = np.sum((samples-mean[:,None])**2,axis=(1,3))
        error = mse[:,index].mean(axis=1)
        for j,world in enumerate(WORLDS):
            for k,cost in enumerate(("air","nh","do")):
                rows.append(dict(seed=seed, method=method, world=world, cost=cost,
                                 gradient_spread=spread[j,k], held_mse=error[j,k]))
    save_complete(pd.DataFrame(rows),folder/"diagnostics.csv")
    return directions, estimates


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("toy","fit","learn","evaluate"))
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    a=p.parse_args()
    toy()
    if a.stage!="toy":
        directions, estimates = prepare(a.seed,a.source,a.out)
        if a.stage!="fit":
            apply(a.seed,a.out,a.stage,a.source,directions,estimates)
