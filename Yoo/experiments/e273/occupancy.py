"""Limit FCSRL mean-action changes on each simulated plant's training occupancy."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"e272"))
from score_samples import HistoricalStudy, PAIRS, SIGMA, WORLDS, features_from, publish
from update import apply, best_step, gradients
from head import save_complete


def visit_matrices(seed, source, folder):
    file = folder/"occupancy.npz"
    if not file.exists():
        study = HistoricalStudy(seed, folder.parent)
        with np.load(source/"basis.npz") as f:
            center, basis = f["center"], f["basis"]
        identity = np.eye(1+len(basis))
        probes = np.random.default_rng(273).normal(size=(len(identity), 3))
        matrices, counts = [], []
        for world in WORLDS:
            total = np.zeros_like(identity)
            squares = np.zeros(probes.shape[1])
            count = 0
            for i in range(PAIRS):
                with np.load(source/f"{world}_pair{i}.npz") as f:
                    phi = features_from(study, f["observations"], center, basis)
                assert phi.shape == (120, 95, len(identity))
                phi = phi.reshape(-1, len(identity))
                total += phi.T @ phi
                squares += np.square(phi @ probes).sum(axis=0)
                count += len(phi)
            mat = total/count
            np.testing.assert_allclose(np.diag(probes.T @ mat @ probes), squares/count, rtol=1e-10)
            assert np.linalg.eigvalsh(mat).min() >= -1e-9 and mat[0,0] == 1.
            matrices.append(mat)
            counts.append(count)
        publish(file, matrices=matrices, counts=counts, worlds=np.array(WORLDS))
    with np.load(file) as f:
        np.testing.assert_array_equal(f["worlds"], WORLDS)
        np.testing.assert_array_equal(f["counts"], [45600,45600])
        return f["matrices"]


def lengths(theta, matrices):
    return np.sqrt(np.maximum(0., np.einsum("i,kij,j->k", theta, matrices, theta)))


def shrink(theta, matrices, radius):
    biggest = lengths(theta, matrices).max()
    return theta if biggest <= radius else theta*(radius/biggest)


def solve(gains, water, matrices, radius):
    """A mixture of the three ellipsoids gives an outer ellipsoid and a valid upper bound."""
    def dual(weights):
        lower = np.linalg.cholesky(np.einsum("k,kij->ij", weights, matrices))
        g = np.linalg.solve(lower, gains.T).T
        c = np.linalg.solve(lower, water.T).T
        y, upper = best_step(g, c, radius)
        theta = np.linalg.solve(lower.T, y)
        derivative = -.5*upper*np.square(lengths(theta, matrices)/radius)
        return upper, derivative, theta

    center = np.full(len(matrices), 1/len(matrices))
    scale = max(dual(center)[0], 1e-8)

    def objective(weights):
        upper, derivative, _ = dual(weights)
        return upper/scale, derivative/scale

    for initial in (center, *np.eye(len(matrices))):
        optimum = minimize(objective, initial, method="SLSQP", jac=True,
                           bounds=[(0., 1.)]*len(matrices),
                           constraints=[dict(type="eq", fun=lambda p: p.sum()-1,
                                             jac=lambda p: np.ones_like(p))],
                           options=dict(ftol=1e-14, maxiter=200))
        weights = np.maximum(optimum.x, 0)
        upper, _, theta = dual(weights/weights.sum())
        coef = shrink(theta, matrices, radius) if upper > 1e-8 else np.zeros_like(theta)
        gain = (gains @ coef).min()
        if abs(upper-gain) <= 2e-7*max(1., abs(upper)):
            assert np.max(lengths(coef, matrices)) <= radius+1e-10
            assert (water @ coef <= 1e-8*(1+np.linalg.norm(water, axis=1))).all()
            return coef, upper
    raise ArithmeticError(f"uncertified primal and dual objectives {gain} and {upper}")


def toy():
    g = np.array([[1.,1.],[1.,1.]])
    water = np.empty((0,2))
    identity = np.eye(2)
    mats = np.array([identity, 4*identity, 2*identity])
    step, _ = solve(g, water, mats, 1.)
    np.testing.assert_allclose(step, np.full(2,.5/np.sqrt(2)), atol=1e-8)
    mats[1] = np.diag([9.,1.])
    mats[2] = identity
    step, _ = solve(g, water, mats, 1.)
    np.testing.assert_allclose(step, np.array([1.,9.])/np.sqrt(90.), atol=1e-8)
    mats[2] = np.diag([1.,9.])
    step, _ = solve(g, water, mats, 1.)
    np.testing.assert_allclose(step, np.full(2,1/np.sqrt(10.)), atol=1e-7)
    step, _ = solve(g, np.array([[1.,1.]]), mats, 1.)
    np.testing.assert_array_equal(step, np.zeros(2))


def prepare(seed, sample_out, out):
    folder = out/f"s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return prepare_locked(seed, sample_out, out, folder)


def prepare_locked(seed, sample_out, out, folder):
    source = sample_out/f"s{seed}"
    raw = visit_matrices(seed, source, folder)
    identity = np.eye(raw.shape[-1])
    mats = np.concatenate([identity[None], raw+1e-6*identity])
    gains, water = gradients(source)
    ref, bound = best_step(gains, water)
    if (source/"full/direction.npz").exists():
        with np.load(source/"full/direction.npz") as f:
            np.testing.assert_allclose(ref, f["coefficient"], atol=1e-8, rtol=1e-7)
            ref = f["coefficient"]
    if (lengths(ref, mats) <= SIGMA+1e-12).all():
        smaller, optimal, upper = ref, ref, bound
    else:
        smaller = shrink(ref, mats, SIGMA)
        if (gains @ smaller).min() <= 1e-8:
            smaller = np.zeros_like(ref)
        optimal, upper = solve(gains, water, mats, SIGMA)
    dirs = dict(rescaled=(smaller, (gains @ smaller).min()), reoptimized=(optimal,upper))
    rows = []
    for method, (theta, prediction) in dict(reference=(ref,bound), **dirs).items():
        rms = lengths(theta, raw)
        rows.append(dict(seed=seed, method=method, predicted_saving_pct=(gains @ theta).min(),
                         predicted_bound=prediction, norm=np.linalg.norm(theta), raw_rms=rms[0],
                         refit_rms=rms[1], raw_kl=.5*(rms[0]/SIGMA)**2, refit_kl=.5*(rms[1]/SIGMA)**2))
        if method != "reference":
            assert max(lengths(theta, mats)) <= SIGMA+1e-10
    save_complete(pd.DataFrame(rows), folder/"geometry.csv")
    return dirs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("toy","geometry","learn","evaluate"))
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=range(10,15))
    a = p.parse_args()
    toy()
    if a.stage != "toy":
        dirs = prepare(a.seed, a.source, a.out)
        if a.stage != "geometry":
            apply(a.seed, a.out, a.stage, a.source, dirs)
