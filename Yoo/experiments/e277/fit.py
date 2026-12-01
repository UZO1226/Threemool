"""Fit the same output head with an additional daily mean NH4 limit in each plant."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e276"))
from update_pair import BINS, HistoricalStudy, NORMALIZER, SIGMA, WORLDS, best_step, branch_draws, features_from, publish
from update import apply

LIMIT_NH4 = .05


def bounded_step(gains, gradients, limits, radius):
    """Solve in the span of the gradients and certify with a feasible dual point."""
    gains = np.asarray(gains, dtype=float)
    gradients = np.asarray(gradients, dtype=float)
    limits = np.asarray(limits, dtype=float)
    assert (limits >= 0).all()
    norms = np.linalg.norm(gradients, axis=1)
    active = norms > 0
    normals = gradients[active] / norms[active, None]
    bounds = limits[active] / (radius * norms[active])
    gain_scale = max(np.linalg.norm(gains, axis=1).max(), 1e-12)
    gain = gains / gain_scale
    rows = np.vstack([gain, normals])
    _, values, axes = np.linalg.svd(rows, full_matrices=False)
    axes = axes[values > np.finfo(float).eps * max(rows.shape) * values[0]]
    g, c = gain @ axes.T, normals @ axes.T
    # z contains the unit-ball coordinates followed by the common lower bound on the two gains.
    linear = np.vstack([np.column_stack([g, -np.ones(2)]),
                        np.column_stack([-c, np.zeros(len(c))])])
    offset = np.r_[0., 0., bounds]
    objective = np.r_[np.zeros(len(axes)), -1.]
    constraints = [
        dict(type="ineq", fun=lambda z: linear @ z + offset, jac=lambda z: linear),
        dict(type="ineq", fun=lambda z: 1 - z[:-1] @ z[:-1], jac=lambda z: np.r_[-2*z[:-1], 0.]),
    ]
    solution = minimize(lambda z: objective @ z, np.zeros_like(objective), jac=lambda z: objective,
                        constraints=constraints, method="SLSQP", options=dict(ftol=1e-13, maxiter=1000))
    step = radius * solution.x[:-1] @ axes
    # Normalize the two objective multipliers to a simplex; any such dual weights yield an upper bound.
    weights = np.maximum(solution.multipliers[:2], 0.)
    assert weights.sum() > 0, solution.message
    weights /= weights.sum()
    prices = np.maximum(solution.multipliers[2:2+len(c)], 0.)
    dual = radius * gain_scale * (np.linalg.norm(weights @ gain - prices @ normals) + prices @ bounds)
    assert np.linalg.norm(step) <= radius + 1e-10, solution.message
    assert np.max((gradients @ step - limits)[active] / norms[active], initial=0.) <= 1e-10
    np.testing.assert_allclose((gains @ step).min(), dual, atol=1e-8 + 2e-7*gain_scale*radius, rtol=0,
                               err_msg=solution.message)
    return step, dual


def test_solver():
    g = np.array([[1., 0.], [0., 1.]])
    normals = np.eye(2)
    for bounds, optimum in (([2.,2.], 1/np.sqrt(2)), ([.1,2.],.1), ([.1,.1],.1), ([0.,0.],0.)):
        x, upper = bounded_step(g, normals, bounds, 1.)
        np.testing.assert_allclose([min(g @ x), upper], optimum, atol=1e-8)
    # Both plants demand reductions in distinct coordinates; their two bounds bind simultaneously.
    x, upper = bounded_step(np.array([[1.,1.],[1.,1.]]), normals, [.1,.2], 1.)
    np.testing.assert_allclose(x, [.1,.2], atol=1e-8)
    np.testing.assert_allclose(upper, .3, atol=1e-8)


def mean_slope(study, source, paths, world, center, basis):
    with np.load(source / f"{world}_baseline.npz") as f:
        observations, day, member = f["observations"], f["day"], f["member"]
    times, radii = branch_draws(study.seed, len(day))
    total = np.zeros(1 + len(center))
    for index, (lo, hi) in enumerate(BINS):
        with np.load(paths / f"{world}_stratum{index}.npz") as f:
            for key, value in (("time",times[index]), ("radius",radii[index]), ("day",day), ("member",member)):
                np.testing.assert_array_equal(f[key], value)
            obs = observations[np.arange(len(day)), times[index]]
            np.testing.assert_array_equal(obs, f["branch_observation"])
            nh = f["next_state"][..., 0]
        pre = np.arange(95)[None,:] < times[index,:,None]
        assert nh.shape == (2,60,95) and np.isfinite(nh).all()
        np.testing.assert_array_equal(nh[0][pre], nh[1][pre])
        difference = (nh[0] - nh[1]).sum(axis=1) / 95
        np.testing.assert_allclose(difference, nh.mean(axis=2)[0] - nh.mean(axis=2)[1], atol=1e-13)
        phi = features_from(study, obs[:,None,:], center, basis)[:,0]
        total += (hi-lo) * (difference @ phi) / (len(day)*NORMALIZER)
    return total


def fit(seed, source, paired, out):
    study = HistoricalStudy(seed, out)
    src, paths = source / f"s{seed}", paired / f"s{seed}"
    with np.load(src / "basis.npz") as f:
        center, basis = f["center"], f["basis"]
    with np.load(paths / "fit.npz") as f:
        idx = list(f["methods"]).index("remaining")
        slopes = f["slopes"][:,:,idx].sum(axis=1)
        gains = -100 * slopes[:,0] / f["air"][:,None]
    water = slopes[:,1:].reshape(4,-1)
    mean = np.stack([mean_slope(study, src, paths, w, center, basis) for w in WORLDS])
    reference, upper = best_step(gains, water)
    if np.all(mean @ reference <= LIMIT_NH4):
        learned, bound = reference.copy(), upper
    else:
        learned, bound = bounded_step(gains, np.vstack([water,mean]), [0.]*4+[LIMIT_NH4]*2, SIGMA)
    assert np.max(mean @ learned) <= LIMIT_NH4 + 1e-8
    assert np.max(water @ learned) <= 1e-6
    publish(study.out / "fit.npz", gains=gains, water=water, mean=mean, screen=reference, joint=learned,
            screen_bound=upper, joint_bound=bound)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("toy","fit","learn","evaluate"))
    p.add_argument("source", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=range(10,15))
    a = p.parse_args()
    test_solver()
    if a.stage == "fit":
        folder = a.out / f"s{a.seed}"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/".fit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (folder/"fit.npz").exists():
                fit(a.seed, a.source, a.paired, a.out)
    if a.stage in ("learn","evaluate"):
        with np.load(a.out / f"s{a.seed}/fit.npz") as f:
            directions = {m:(f[m],f[f"{m}_bound"].item()) for m in ("screen","joint")}
            gradients = {m:(f["gains"],f["water"]) for m in directions}
        with np.load(a.paired / f"s{a.seed}/remaining/direction.npz") as reference:
            np.testing.assert_array_equal(directions["screen"][0],reference["coefficient"])
            np.testing.assert_allclose(directions["screen"][1],reference["dual_bound"],atol=1e-8)
        apply(a.seed, a.out, a.stage, a.source, directions, gradients, record_nh4=True,
              check_nh4_limit=LIMIT_NH4, additional_sources=[a.paired / f"s{a.seed}/remaining"])
