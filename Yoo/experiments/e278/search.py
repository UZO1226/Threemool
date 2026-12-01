"""Compare measured whole-policy proposals for a frozen FCSRL output layer."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e272"))
from update import Direction, HistoricalStudy, WORLDS, ZERO, load_head, publish, save_complete, save_head, shared_originals

METHODS = ("isotropic", "guided")
RADIUS = .05
LEVEL_LIMIT = .05


def proposals(seed, guide):
    assert guide.shape == (65,) and np.isfinite(guide).all()
    rng = np.random.default_rng(278000 + seed)
    z = rng.normal(size=(4, 65))
    v = rng.normal(size=(4, 1))
    norm = np.linalg.norm(guide)
    mixed = z / np.sqrt(130) + v * guide / (np.sqrt(2) * norm) if norm else z
    result = {}
    for name, directions in zip(METHODS, (z, mixed)):
        plus = directions * (RADIUS / np.linalg.norm(directions, axis=1, keepdims=True))
        result[name] = np.stack([plus, -plus], axis=1).reshape(8, 65)
    return result


def choose(base, costs):
    """Return -1 for the unmodified policy. Axes are candidate, plant and cost."""
    assert base.shape == (2, 4) and costs.shape[1:] == base.shape
    assert np.isfinite(costs).all() and np.isfinite(base).all() and (base[:, 0] > 0).all()
    delta = costs - base
    saves = -100 * delta[:, :, 0] / base[:, 0]
    valid = ((saves > 0).all(axis=1) & (delta[:, :, 1:3] <= 1e-7).all(axis=(1, 2))
             & (delta[:, :, 3] <= LEVEL_LIMIT).all(axis=1))
    feasible = np.flatnonzero(valid)
    best = int(feasible[np.argmax(saves[feasible].min(axis=1))]) if len(feasible) else -1
    return best, valid, saves


def toy():
    direction = np.arange(65, dtype=float)
    draws = proposals(12, direction)
    for coeff in draws.values():
        np.testing.assert_allclose(np.linalg.norm(coeff, axis=1), RADIUS)
        np.testing.assert_array_equal(coeff[::2], -coeff[1::2])
    empty = proposals(12, direction * 0)
    np.testing.assert_array_equal(empty["guided"], empty["isotropic"])
    np.testing.assert_array_equal(empty["isotropic"], draws["isotropic"])
    assert not np.array_equal(draws["guided"], draws["isotropic"])
    base = np.array([[10., 1., 1., 0.], [100., 1., 1., 0.]])
    costs = np.broadcast_to(base, (4, 2, 4)).copy()
    assert choose(base, costs)[0] == -1
    costs[:, :, 0] = [[5., 102.], [9., 85.], [9., 85.], [6., 76.]]
    costs[1:3, 0, 3] = LEVEL_LIMIT
    costs[3, 1, 3] = np.nextafter(LEVEL_LIMIT, np.inf)
    assert choose(base, costs)[0] == 1
    costs[1, 1, 2] += .25
    assert choose(base, costs)[0] == 2


def measure(study, period, scale):
    coords = [scale, 0., 0.]
    data = []
    for world in WORLDS:
        outcomes = study.run(period, coords, world)
        with np.load(study.run_path(period, coords, world)) as run:
            assert run["nh4"].shape == (60, 95)
            np.testing.assert_array_equal(15 * (run["nh4"] > 4).sum(axis=1), outcomes[:, 1])
            data.append([*outcomes.mean(axis=0), run["nh4"].mean()])
    return np.asarray(data)


def set_direction(study, original, coefficient, basis, center):
    weights = coefficient[1:] @ basis
    study.head = Direction(original, weights, coefficient[0] - weights @ center)


def check_direction(study, seed, method, has_candidate):
    attempts = []
    base_check = measure(study, "check", 0.)
    scale = 0.
    for size in ((1., .5, .25) if has_candidate else ()):
        after = measure(study, "check", size)
        passed = choose(base_check, after[None])[0] == 0
        for world, diff in zip(WORLDS, after - base_check):
            attempts.append(dict(seed=seed, method=method, scale=size, world=world, air=diff[0],
                                 nh=diff[1], do=diff[2], mean_nh4_change=diff[3], accepted=passed))
        if passed:
            scale = size
            break
    return scale, attempts


def train(study, folder, seed, source, prior, draws, basis, center, original):
    study.out = folder / "baseline"
    study.head = original
    baseline = measure(study, "fit", 0.)
    for world in WORLDS:
        with np.load(source / f"{world}_baseline.npz") as stored, np.load(study.run_path("fit", ZERO, world)) as actual:
            for key in ("member", "day"):
                np.testing.assert_array_equal(actual[key], stored[key])
            np.testing.assert_allclose(actual["outcomes"], stored["costs"].sum(axis=1), rtol=0, atol=1e-7)
    obs = study.check_observations
    hidden = (original.hidden(obs) - center) @ basis.T
    normalized = study.agent._t(study.agent.obs_normalizer(obs))
    with torch.no_grad():
        original_means = study.agent.dist(normalized).mean.numpy().ravel().copy()
    choices, candidates, attempts = [], [], []
    for method in METHODS:
        coefficients = draws[method]
        observed = []
        for index, coef in enumerate(coefficients):
            study.out = folder / method / f"candidate{index}"
            study.out.mkdir(parents=True, exist_ok=True)
            identity = study.out / "proposal.npz"
            if identity.exists():
                with np.load(identity) as stored:
                    np.testing.assert_array_equal(stored["coefficient"], coef)
            else:
                assert not (study.out / "fit").exists()
                publish(identity, coefficient=coef)
            set_direction(study, original, coef, basis, center)
            study.head.set([1., 0., 0.])
            with torch.no_grad():
                changed_means = study.agent.dist(normalized).mean.numpy().ravel()
            np.testing.assert_allclose(changed_means - original_means, coef[0] + hidden @ coef[1:],
                                       atol=1.5e-6, rtol=1e-5)
            observed.append(measure(study, "fit", 1.))
        costs = np.asarray(observed)
        winner, eligible, savings = choose(baseline, costs)
        for index, pair in enumerate(costs - baseline):
            for world, saving, diff in zip(WORLDS, savings[index], pair):
                candidates.append(dict(seed=seed, method=method, candidate=index, world=world, eligible=eligible[index],
                                       saving_pct=saving, air=diff[0], nh=diff[1], do=diff[2], mean_nh4_change=diff[3]))
        coefficient = coefficients[winner] if winner >= 0 else np.zeros(65)
        study.out = folder / method
        shared_originals(seed, study.out, [prior / "joint"])
        set_direction(study, original, coefficient, basis, center)
        publish(study.out / "direction.npz", coefficient=coefficient, proposals=coefficients, winner=winner)
        scale, checked = check_direction(study, seed, method, winner >= 0)
        attempts.extend(checked)
        choices.append(dict(seed=seed, method=method, candidate=winner, scale=scale))
    save_complete(pd.DataFrame(candidates), folder / "candidates.csv")
    columns = ["seed","method","scale","world","air","nh","do","mean_nh4_change","accepted"]
    save_complete(pd.DataFrame(attempts, columns=columns), folder / "backtracking.csv")
    save_complete(pd.DataFrame(choices), folder / "selection.csv")


def evaluate(study, folder, seed, basis, center, original):
    stats = []
    for rule in pd.read_csv(folder / "selection.csv").itertuples():
        study.out = folder / rule.method
        with np.load(study.out / "direction.npz") as archive:
            coef = archive["coefficient"]
        set_direction(study, original, coef, basis, center)
        coords = [rule.scale, 0., 0.]
        study.head.set(coords)
        obs = study.check_observations
        actions = study.agent.act_det(obs)
        save_head(study.agent, study.checkpoint, rule.scale * coef, study.out / "head.npz")
        study.head.set(ZERO)
        load_head(study.agent, study.checkpoint, study.out / "head.npz")
        np.testing.assert_array_equal(study.agent.act_det(obs), actions)
        for period in ("early", "late"):
            base = study.score(period, ZERO)
            delta = study.score(period, coords) - base
            for world, before, diff in zip(WORLDS, base, delta):
                saving = -100 * diff[0] / before[0]
                stats.append(dict(seed=seed, method=rule.method, period=period, world=world, saving_pct=saving,
                                  air=diff[0], nh=diff[1], do=diff[2], passed=saving >= .5 and max(diff[1:]) <= 1e-7))
    save_complete(pd.DataFrame(stats), folder / "metrics.csv")


def run(source, prior, out, seed):
    folder = out / f"s{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / ".search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "metrics.csv").exists():
            return
        study = HistoricalStudy(seed, out, record_fit_nh4=True, record_check_nh4=True, record_nh4=True)
        original = study.head
        src, previous = source / f"s{seed}", prior / f"s{seed}"
        with np.load(src / "basis.npz") as features, np.load(previous / "fit.npz") as guidance:
            center, basis = features["center"], features["basis"]
            draws = proposals(seed, guidance["joint"])
        if not (folder / "selection.csv").exists():
            train(study, folder, seed, src, previous, draws, basis, center, original)
        evaluate(study, folder, seed, basis, center, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "prior", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    parser.add_argument("--toy-only", action="store_true")
    args = parser.parse_args()
    toy()
    if not args.toy_only:
        run(args.source, args.prior, args.out, args.seed)
