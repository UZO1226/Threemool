"""Fit and execute full or restricted FCSRL head directions using a shared set of score samples."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
import torch

from score_samples import HistoricalStudy, PAIRS, ROOT, SIGMA, WORLDS, publish
from head import load_head, save_complete, save_head

METHODS = ("full", "three", "air_only")
ZERO = np.zeros(3)


def best_step(gains, water, radius=SIGMA):
    """A primal feasible step and its dual upper bound certify the max-min linear objective."""
    norm = np.linalg.norm(water, axis=1)
    c = water[norm > 0] / norm[norm > 0, None]
    scale = max(np.linalg.norm(gains, axis=1).max(), 1e-12)
    g = gains/scale
    # Minimize the norm of a convex combination of the two gains minus nonnegative constraint normals.
    a = np.column_stack([g[0] - g[1], -c.T])
    dual = lsq_linear(a, -g[1], bounds=(np.zeros(a.shape[1]), np.r_[1., np.full(len(c), np.inf)]),
                      method="bvls", tol=1e-13)
    assert dual.success, dual.message
    residual = g[1] + a @ dual.x
    upper = radius * scale * np.linalg.norm(residual)
    step = radius * residual / np.linalg.norm(residual) if upper > 1e-8 else np.zeros_like(residual)
    assert np.linalg.norm(step) <= radius + 1e-10
    assert (c @ step <= 1e-8).all()
    primal = (gains @ step).min()
    np.testing.assert_allclose(primal, upper, atol=1e-8 + 1e-9*scale*radius, rtol=1e-8)
    return step, upper


def gradients(folder):
    rows, baselines = [], []
    for world in WORLDS:
        with np.load(folder/f"{world}_baseline.npz") as f:
            base = f["costs"]
            day, member = f["day"], f["member"]
        baselines.append(base[:, :, 0].sum(axis=1).mean())
        parts = []
        for i in range(PAIRS):
            with np.load(folder/f"{world}_pair{i}.npz") as f:
                np.testing.assert_array_equal(f["day"], np.tile(day, 2))
                np.testing.assert_array_equal(f["member"], np.tile(member, 2))
                np.testing.assert_array_equal(f["noise"][:len(base)], -f["noise"][len(base):])
                parts.append(f["gradient"].mean(axis=0))
        rows.append(np.mean(parts, axis=0))
    costs = np.stack(rows)
    return -100*costs[:, 0]/np.asarray(baselines)[:, None], costs[:, 1:].reshape(4, -1)


class Direction:
    def __init__(self, original, delta_w, delta_b):
        self.original = original
        self.delta_w = delta_w
        self.delta_b = delta_b

    @torch.no_grad()
    def set(self, coordinates):
        alpha, spare1, spare2 = coordinates
        assert spare1 == spare2 == 0 and 0 <= alpha <= 1
        h = self.original
        offset = torch.as_tensor(alpha*self.delta_w, dtype=h.weight.dtype)
        h.layer.weight.copy_(h.weight + offset)
        h.layer.bias.copy_(h.bias + float(alpha*self.delta_b))


def shared_originals(seed, folder, check_sources=()):
    source = ROOT/f"e264_head/s{seed}"
    name = "_".join(float(0).hex() for _ in range(3))+".npz"
    for period in ("check","early","late"):
        for world in WORLDS:
            dest = folder/period/world/name
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.exists():
                original = source/period/world/name
                if period == "check":
                    for prior in check_sources:
                        candidate = prior/period/world/name
                        if not candidate.exists():
                            continue
                        with np.load(candidate) as archive:
                            if "nh4" not in archive:
                                continue
                            with np.load(original) as reference:
                                for key in ("theta","member","day","outcomes"):
                                    np.testing.assert_array_equal(archive[key],reference[key])
                            levels = archive["nh4"]
                            assert levels.shape == (60,95) and np.isfinite(levels).all()
                            np.testing.assert_array_equal(15*(levels>4).sum(axis=1),archive["outcomes"][:,1])
                        original = candidate
                        break
                dest.hardlink_to(original)


def actor_directions(gains, water):
    result = {}
    for method in METHODS:
        size = 3 if method == "three" else gains.shape[1]
        c = water[:, :size] if method != "air_only" else np.empty((0, size))
        step, upper = best_step(gains[:, :size], c)
        result[method] = np.pad(step, (0, gains.shape[1] - size)), upper
    return result


def reuse_rollouts(where, sources, coef):
    for source in sources:
        if not (source/"direction.npz").exists():
            continue
        with np.load(source/"direction.npz") as original:
            if not np.array_equal(coef, original["coefficient"]):
                continue
        for period in ("check", "early", "late"):
            for world in WORLDS:
                for path in (source/period/world).glob("*.npz"):
                    dest = where/period/world/path.name
                    if not dest.exists():
                        dest.hardlink_to(path)


def apply(seed, out, stage, sample_out=None, directions=None, method_gradients=None, record_nh4=False,
          check_nh4_limit=None, additional_sources=(), retain_check_nh4=()):
    sample_folder = (sample_out or out)/f"s{seed}"
    folder = out/f"s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".update.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        finished = folder/("selection.csv" if stage == "learn" else "metrics.csv")
        if finished.exists():
            return
        study = HistoricalStudy(seed, out, record_nh4=record_nh4, record_check_nh4=check_nh4_limit is not None)
        original = study.head
        gains, water = gradients(sample_folder)
        with np.load(sample_folder/"basis.npz") as f:
            center, basis, sd = f["center"], f["basis"], f["sd"]
        assert gains.shape[1] == 1 + len(basis)
        result, attempts = [], []
        if stage == "evaluate":
            selection = pd.read_csv(folder/"selection.csv", float_precision="round_trip").set_index("method")
        methods = directions if directions is not None else actor_directions(gains, water)
        sources = [sample_folder/"full"] if sample_out else []
        sources.extend(additional_sources)
        for method, (coef, upper) in methods.items():
            study.record_check_nh4 = check_nh4_limit is not None or method in retain_check_nh4
            if method_gradients is not None:
                gains, water = method_gradients[method]
            where = folder/method
            shared_originals(seed, where, sources if study.record_check_nh4 else ())
            study.out = where
            if stage == "evaluate" or (where/"direction.npz").exists():
                # The selected line is fixed by training even if a solver's last bit differs on replay.
                with np.load(where/"direction.npz") as f:
                    np.testing.assert_allclose(coef, f["coefficient"], atol=1e-8, rtol=1e-7)
                    coef = f["coefficient"]
            reuse_rollouts(where, sources, coef)
            sources.append(where)
            relative_sd = sd / np.maximum(sd, .01*sd.max())
            rms = np.sqrt(coef[0]**2 + (7979/7980)*np.sum((coef[1:]*relative_sd)**2))
            assert rms <= SIGMA + 1e-9
            dw = coef[1:] @ basis
            db = coef[0] - dw @ center
            study.head = Direction(original, dw, db)
            study.head.set(ZERO)
            obs = study.check_observations
            normalized = study.agent._t(study.agent.obs_normalizer(obs))
            with torch.no_grad():
                old = study.agent.dist(normalized).mean.numpy().ravel().copy()
                study.head.set([1.,0.,0.])
                shifted = study.agent.dist(normalized).mean.numpy().ravel()
            hidden = original.hidden(obs)
            predicted = coef[0] + ((hidden-center) @ basis.T) @ coef[1:]
            np.testing.assert_allclose(shifted-old, predicted, atol=1.5e-6, rtol=1e-5)
            study.head.set(ZERO)
            if stage == "learn":
                publish(where/"direction.npz", coefficient=coef, weight_delta=dw, bias_delta=db,
                        predicted_gain=gains @ coef, predicted_water=water @ coef, dual_bound=upper)
                alpha = 0.
                base = study.score("check", ZERO)
                if check_nh4_limit is not None:
                    baseline_nh4 = study.check_nh4(ZERO)
                for scale in ((1., .5, .25) if coef.any() else ()):
                    delta = study.score("check", [scale, 0., 0.]) - base
                    accepted = (delta[:, 0] < 0).all() and (method == "air_only" or delta[:, 1:].max() <= 1e-7)
                    if check_nh4_limit is not None:
                        concentration_change = study.check_nh4([scale,0.,0.]) - baseline_nh4
                        accepted = accepted and (concentration_change <= check_nh4_limit).all()
                    for idx, (world, d) in enumerate(zip(WORLDS, delta)):
                        row = dict(seed=seed,method=method,world=world,scale=scale,air=d[0],nh=d[1],
                                   do=d[2],accepted=accepted)
                        if check_nh4_limit is not None:
                            row["mean_nh4_change"] = concentration_change[idx]
                        attempts.append(row)
                    if accepted:
                        alpha = scale
                        break
                result.append(dict(seed=seed, method=method, scale=alpha, predicted_saving_pct=upper,
                                   step_norm=np.linalg.norm(coef), recorded_action_rms=rms))
            else:
                alpha = selection.loc[method,"scale"]
                for period in ("early", "late"):
                    base = study.score(period, ZERO)
                    diff = study.score(period, [alpha, 0., 0.]) - base
                    for i, world in enumerate(WORLDS):
                        d = diff[i]
                        saving = -100*d[0]/base[i,0]
                        result.append(dict(seed=seed, method=method, period=period, world=world,
                                           air=d[0],nh=d[1],do=d[2],saving_pct=saving,
                                           passed=saving >= .5 and d[1:].max() <= 1e-7))
                study.head.set([alpha,0.,0.])
                actions = study.agent.act_det(obs)
                save_head(study.agent, study.checkpoint, alpha*coef, where/"head.npz")
                study.head.set(ZERO)
                load_head(study.agent, study.checkpoint, where/"head.npz")
                np.testing.assert_array_equal(study.agent.act_det(obs), actions)
                study.head.set(ZERO)
        if stage == "learn":
            columns = ["seed","method","world","scale","air","nh","do","accepted"]
            if check_nh4_limit is not None:
                columns.append("mean_nh4_change")
            save_complete(pd.DataFrame(attempts, columns=columns), folder/"backtracking.csv")
        save_complete(pd.DataFrame(result), finished)


def toy():
    g = np.array([[1.,0.], [0.,1.]])
    s, value = best_step(g, np.empty((0,2)), 1.)
    np.testing.assert_allclose(s, np.ones(2)/np.sqrt(2))
    assert abs(value-1/np.sqrt(2)) < 1e-10
    s, _ = best_step(g, np.array([[1.,0.]]))
    np.testing.assert_array_equal(s, np.zeros(2))
    s, _ = best_step(np.array([[2.,1.],[2.,1.]]), np.array([[1.,0.]]), 1.)
    np.testing.assert_allclose(s, [0.,1.], atol=1e-10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("toy","learn","evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=range(10,15))
    a = p.parse_args()
    toy()
    if a.stage != "toy":
        apply(a.seed, a.out, a.stage)
