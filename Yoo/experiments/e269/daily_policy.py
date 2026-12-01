"""Adapt tomorrow's frozen FCSRL output head using only the operation observed today."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

WORLDS = ("raw", "refit")
MODES = ("adaptive", "frozen20", "prior")
STAGES = ("check", "early", "late")
COLS = ("air", "nh", "do")
WINDOW = 12
SCHEDULES = 4096


def read_paths(folder, stage, world, theta):
    key = "_".join(float(x if x != 0 else 0.).hex() for x in theta)
    with np.load(folder / stage / world / (key + ".npz")) as f:
        np.testing.assert_array_equal(f["theta"], theta)
        days = np.unique(f["day"])
        assert len(days) == (12 if stage in ("fit", "check") else 40)
        np.testing.assert_array_equal(f["day"], np.repeat(days, 5))
        np.testing.assert_array_equal(f["member"], np.tile(np.arange(5), len(days)))
        outcomes = f["outcomes"].reshape(len(days), 5, 3)
        assert np.isfinite(outcomes).all()
    return days, outcomes


def library(root, seed):
    import torch
    checkpoint = root / f"e139/main/prefix108/fcsrl/seed_{seed}/model_final"
    pi = torch.load(checkpoint / "model.pt", weights_only=True, map_location="cpu")["pi"]
    policies = [("original", root / f"e264_head/s{seed}", np.zeros(3), pi["4.weight"].numpy(), pi["4.bias"].numpy())]
    for family, loc in (("pca", "e264_head"), ("pls", "e268_water_head/quality_pls")):
        folder = root / loc / f"s{seed}"
        weights = pd.read_csv(folder / "weights.csv", float_precision="round_trip").set_index("method")
        for method in ("separate", "air_only"):
            theta = weights.loc[method, ["bias", "pc1", "pc2"]].values.astype(float)
            with np.load(folder / f"{method}_head.npz") as f:
                np.testing.assert_array_equal(f["coordinates"], theta)
                assert len(f["files"]) == len(list(checkpoint.iterdir()))
                for name, digest in zip(f["files"], f["sha256"], strict=True):
                    assert sha256((checkpoint / str(name)).read_bytes()).hexdigest() == digest
                policies.append((family + "_" + method, folder, theta, f["weight"], f["bias"]))
    names, heads, dates, paths = [], [], {}, {}
    for name, folder, theta, weight, bias in policies:
        metrics = None if name == "original" else pd.read_csv(folder / "metrics.csv").set_index(
            ["period", "world", "method"])
        same = next((i for i, (w, b) in enumerate(heads)
                     if np.array_equal(w, weight) and np.array_equal(b, bias)), None)
        if same is None:
            heads.append((weight, bias))
            names.append(name)
        for stage in STAGES:
            for world in WORLDS:
                day, record = read_paths(folder, stage, world, theta)
                np.testing.assert_array_equal(dates.setdefault(stage, day), day)
                arms = paths.setdefault((stage, world), [])
                if metrics is not None and stage != "check":
                    method = name.split("_", 1)[1]
                    row = metrics.loc[(stage, world, method)]
                    intact = arms[0][20:].mean(axis=(0, 1))
                    delta, gain, passed = check_performance(record[20:].mean(axis=(0, 1)), intact)
                    np.testing.assert_allclose([*delta, gain], [row.air, row.nh, row.do, row.saving_pct],
                                               atol=1e-7, rtol=0)
                    assert bool(passed) == row.passed
                if same is None:
                    arms.append(record)
                else:
                    np.testing.assert_array_equal(arms[same], record)
    assert dates["check"][-1] < dates["early"][0] and dates["early"][-1] < dates["late"][0]
    return names, {k: np.stack(v, axis=2) for k, v in paths.items()}


def probabilities(estimates):
    eligible = (estimates[:, :, 1:] <= estimates[:, :1, 1:] + 1e-7).all(axis=2)
    assert eligible[:, 0].all()
    air = np.where(eligible, estimates[:, :, 0], np.inf)
    greedy = (air <= air.min(axis=1, keepdims=True) + 1e-7).argmax(axis=1)
    p = np.full(air.shape, .2 / air.shape[1])
    p[np.arange(len(p)), greedy] += .8
    return p


class DailySelector:
    def __init__(self, prior, n):
        self.prior = prior
        self.row = np.arange(n)
        self.sum = np.zeros((n, *prior.shape))
        self.actions = np.zeros((WINDOW, n), dtype=int)
        self.residuals = np.zeros((WINDOW, n, 3))
        self.day = 0

    def probabilities(self):
        return probabilities(self.prior + self.sum / (WINDOW + min(WINDOW, self.day)))

    def observe(self, selected, prob, observed):
        slot = self.day % WINDOW
        if self.day >= WINDOW:
            self.sum[self.row, self.actions[slot]] -= self.residuals[slot]
        residual = (observed - self.prior[selected]) / prob[:, None]
        self.sum[self.row, selected] += residual
        self.actions[slot] = selected
        self.residuals[slot] = residual
        self.day += 1


def operate(prior, paths, draws, mode, offsets=None):
    days, members, arms, _ = paths.shape
    schedules = draws.shape[1]
    assert draws.shape == (days, schedules, members)
    if offsets is not None:
        assert offsets.shape == (days, 3) and np.isfinite(offsets).all()
    member = np.tile(np.arange(members), schedules)
    learner = DailySelector(prior, len(member))
    total = np.zeros((schedules, 3))
    counts = np.zeros(arms, dtype=int)
    choices = []
    for day in range(days):
        if day == 0 or mode == "adaptive" or (mode == "frozen20" and day <= 20):
            p = learner.probabilities()
        np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-12, rtol=0)
        selected = (draws[day].ravel()[:, None] >= np.cumsum(p, axis=1)[:, :-1]).sum(axis=1)
        observed = paths[day, member, selected]
        if mode == "adaptive" or (mode == "frozen20" and day < 20):
            learner.observe(selected, p[learner.row, selected],
                            observed if offsets is None else observed - offsets[day])
        if day >= 20:
            total += observed.reshape(schedules, members, 3).mean(axis=1)
            counts += np.bincount(selected, minlength=arms)
        choices.append(selected)
    return total / (days - 20), counts, np.stack(choices)


def check_performance(actual, baseline):
    delta = actual - baseline
    gain = -100 * delta[..., 0] / baseline[0]
    passed = (gain >= .5) & (delta[..., 1:] <= 1e-7).all(axis=-1)
    return delta, gain, passed


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    metrics, frequencies, joint, fixed = [], [], [], []
    for seed in range(10, 15):
        names, paths = library(root, seed)
        prior = np.stack([paths["check", w] for w in WORLDS]).mean(axis=(0, 1, 2))
        for i, period in enumerate(("early", "late")):
            draws = np.random.default_rng(269000 + 10 * seed + i).random((40, SCHEDULES, 5))
            both = {mode: np.ones(SCHEDULES, bool) for mode in MODES}
            for w in WORLDS:
                dataset = paths[period, w]
                baseline = dataset[20:, :, 0].mean(axis=(0, 1))
                history = {}
                for mode in MODES:
                    actual, count, history[mode] = operate(prior, dataset, draws, mode)
                    assert count.sum() == SCHEDULES * 5 * 20
                    delta, gain, passed = check_performance(actual.mean(axis=0), baseline)
                    ok = check_performance(actual, baseline)[2]
                    both[mode] &= ok
                    metrics.append(dict(seed=seed, period=period, world=w, mode=mode, saving_pct=gain,
                                        **dict(zip(COLS, delta)), passed=passed, schedule_success=ok.mean()))
                    for name, n in zip(names, count):
                        frequencies.append(dict(seed=seed, period=period, world=w, mode=mode, head=name,
                                                selections=n, share=n / count.sum()))
                np.testing.assert_array_equal(history["adaptive"][:21], history["frozen20"][:21])
                for a, name in enumerate(names):
                    delta, gain, passed = check_performance(dataset[20:, :, a].mean(axis=(0, 1)), baseline)
                    fixed.append(dict(seed=seed, period=period, world=w, head=name, saving_pct=gain,
                                      **dict(zip(COLS, delta)), passed=passed))
            for mode in MODES:
                joint.append(dict(seed=seed, period=period, mode=mode, joint_schedules=both[mode].sum(),
                                  joint_probability=both[mode].mean()))
        print("Completed paired single-operator histories", seed, flush=True)
    m, j = pd.DataFrame(metrics), pd.DataFrame(joint)
    group = ["seed", "mode"]
    result = m.groupby(group).passed.all().rename("mean_pass").to_frame()
    result["schedule_pass"] = j.assign(passed=j.joint_probability >= .8).groupby(group).passed.all()
    result["passed"] = result.all(axis=1)
    for name, frame in (("metrics", m), ("joint", j), ("use", pd.DataFrame(frequencies)),
                        ("fixed", pd.DataFrame(fixed)), ("verdict", result.reset_index())):
        frame.to_csv(out / (name + ".csv"), index=False)
    print(result.groupby("mode").passed.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
