"""Fit paired smooth day-bootstrap dynamics and replay logged zonal air."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import lsq_linear
from sklearn.kernel_approximation import RBFSampler

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.environ.get("E1130_OUT", ROOT / "e1130"))
sys.path.insert(0, str(HERE.parent / "e30"))
import surrogate_dw as dw

START = np.arange(12, 61, 12)
KINDS = ("linear", "fourier")


def design(x, kind, basis):
    cols = [np.ones((len(x), 1)), x]
    if kind == "fourier":
        cols.append(basis.transform(x[:, :14]))
    return np.column_stack(cols)


def coefficients(phi, y):
    # Reduce the bound-constrained ridge problem to a small triangular least squares.
    gram = phi.T @ phi
    gram.flat[::len(gram)+1] += np.r_[0., np.ones(len(gram)-1)]
    lower = np.linalg.cholesky(gram)
    rhs = solve_triangular(lower, phi.T @ y, lower=True)
    coeff = np.empty((len(gram), 5))
    for j in range(5):
        signs = np.zeros(len(gram), int)
        signs[1:25] = dw.monotone_constraints(j)
        bounds = (np.where(signs > 0, 0, -np.inf), np.where(signs < 0, 0, np.inf))
        solution = lsq_linear(lower.T, rhs[:, j], bounds=bounds, method="bvls", tol=1e-11)
        assert solution.success and np.all(signs * solution.x >= -1e-10)
        coeff[:, j] = solution.x
    return coeff


def replay(test, xm, xs, coef, hi, kind, basis):
    states, exo, zone = test
    state = states[:, START].reshape(-1, 5).copy()
    prev = zone[:, START-1].reshape(-1, 5)
    path = []
    for k in range(24):
        air = zone[:, START+k].reshape(-1, 5)
        x = dw.features(state, exo[:, START+k].reshape(-1, 9), air, prev)
        state = np.clip(state + design((x-xm)/xs, kind, basis) @ coef, 0, hi)
        path.append(state.reshape(len(states), len(START), 5).copy())
        prev = air
    return np.stack(path, axis=2)


def run(fit):
    prep = ROOT / "e139/main/prefix108/prepared/data.pkl"
    source = pd.read_pickle(prep)
    frame = source["data"]
    train = np.array(source["days"]["train"])
    with np.load(ROOT / "e1122/dev_raw_0.npz") as z:
        days = z["day"]
        state = z["state"]
        zone = z["zone"]
        np.testing.assert_array_equal(z["start"], START)
    assert len(set(train)) == len(train) == 108 and len(days) == 27 and not set(train)&set(days)
    x, y = dw.build_arrays(frame, train)
    assert x.shape == (108*95,24) and y.shape == (108*95,5)
    def recorded(cols, day_list):
        return np.stack([frame.loc[str(day),cols].to_numpy(float) for day in day_list])
    np.testing.assert_array_equal(recorded(dw.STATE, days), state)
    np.testing.assert_array_equal(recorded(dw.ZONES, days), zone)
    hi = recorded(dw.STATE, train).max(axis=(0,1))*1.1
    test = state, recorded(dw.EXO, days), zone
    draw = np.random.default_rng(113000+fit).integers(108, size=108)
    indices = (draw[:,None]*95 + np.arange(95)).ravel()
    basis = RBFSampler(gamma=1/14, n_components=128, random_state=1130).fit(np.zeros((1,14)))
    samples, means, scales = [], [], []
    coefs = {k:[] for k in KINDS}
    paths = {k:[] for k in KINDS}
    for member in range(5):
        rows = np.random.RandomState(100*fit+member).choice(indices.size, int(.8*indices.size), replace=False)
        take = indices[rows]
        xt, yt = x[take], y[take]
        xm, xs = xt.mean(0), xt.std(0)
        xs[xs < 1e-8] = 1.
        samples.append(take)
        means.append(xm)
        scales.append(xs)
        for kind in KINDS:
            phi = design((xt-xm)/xs, kind, basis)
            coef = coefficients(phi, yt)
            path = replay(test, xm, xs, coef, hi, kind, basis)
            assert np.isfinite(path).all()
            coefs[kind].append(coef)
            paths[kind].append(path)
    OUT.mkdir(exist_ok=True, parents=True)
    temp = OUT/f"fit_{fit}.part.npz"
    np.savez_compressed(temp, day=days, train=train, start=START, draw=draw, samples=samples,
                        xm=means, xs=scales, hi=hi, frequency=basis.random_weights_, phase=basis.random_offset_,
                        **{f"coef_{k}":coefs[k] for k in KINDS}, **paths)
    temp.replace(OUT/f"fit_{fit}.npz")
    print(f"fit {fit}: two families, five paired members, {len(days)} dates", flush=True)


def smoke():
    rng = np.random.default_rng(1130)
    x = rng.normal(size=(200,24))
    y = rng.normal(size=(200,5))
    basis = RBFSampler(gamma=1/14, n_components=128, random_state=1130).fit(x[:,:14])
    for kind in KINDS:
        phi = design(x, kind, basis)
        c = coefficients(phi,y)
        penalty = np.eye(phi.shape[1])[1:]
        mat = np.vstack([phi,penalty])
        for j in range(5):
            sign = np.r_[0, dw.monotone_constraints(j), np.zeros(phi.shape[1]-25)]
            expected = lsq_linear(mat,np.r_[y[:,j],np.zeros(len(penalty))],
                                  bounds=(np.where(sign>0,0,-np.inf),np.where(sign<0,0,np.inf)),method="bvls")
            np.testing.assert_allclose(c[:,j],expected.x,atol=1e-8)
    print("direct bounded ridge objective verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fit", type=int, choices=range(8), nargs="?")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
    elif args.fit is not None:
        run(args.fit)
    else:
        parser.error("provide a fit number or smoke")
