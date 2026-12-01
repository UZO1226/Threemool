"""Estimate quality changes under two supplied air sequences using a reference process trajectory."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

METHODS = ("aligned", "uncorrected", "zero", "shifted")
QUALITY = ("nh", "do")


def rollout(dynamics, initial, exo, zones, initial_zone, members, reference=None):
    state, prev = initial, initial_zone
    following = np.empty((len(initial), zones.shape[1], initial.shape[1]))
    for t in range(zones.shape[1]):
        next_state = dynamics.step(state, exo[:, t], zones[:, t], prev, members)
        if reference is not None:
            target, predicted = reference
            next_state = np.maximum(0., target[:, t] + (next_state - predicted[:, t]))
        following[:, t] = next_state
        state, prev = next_state, zones[:, t]
    assert np.isfinite(following).all()
    return following


def conditional_predictions(model, initial, factual, exo, zones, initial_zone, members):
    previous_states = np.concatenate([initial[:, None], factual[:, :-1]], axis=1)
    previous_zones = np.concatenate([initial_zone[:, None], zones[:, :-1]], axis=1)
    return np.stack([model.step(previous_states[:, t], exo[:, t], zones[:, t], previous_zones[:, t], members)
                     for t in range(zones.shape[1])], axis=1)


def violation_minutes(states):
    return 15 * np.stack([(states[:, :, 0] > 4.).sum(1), (states[:, :, 2:].max(2) > 2.).sum(1)], axis=1)


def archive(root, period, world, seed, scale):
    path = (root / "e201" / world / f"p108_s{seed}" / f"shield_actor_{scale}.npz" if period == "early"
            else root / "e260_cross/c108_p108" / world / f"s{seed}_{scale}.npz")
    with np.load(path) as f:
        assert f["air"].shape == (200, 95)
        dates = np.unique(f["day"])[20:]
        grid = pd.MultiIndex.from_product([dates, np.arange(5)])
        observed = pd.MultiIndex.from_arrays([f["day"], f["member"]])
        assert observed.is_unique
        indices = observed.get_indexer(grid)
        assert len(grid) == 100 and min(indices) >= 0
        return {k: f[k][indices] for k in ("day","member","air","nh4","max_do")}


def known_path(dynamics, trace, initial, exo, zones, initial_zone, members):
    truth = rollout(dynamics, initial, exo, zones, initial_zone, members)
    np.testing.assert_array_equal(truth[:, :, 0], trace["nh4"])
    np.testing.assert_array_equal(truth[:, :, 2:].max(axis=2), trace["max_do"])
    return truth


def estimates(model, initial, exo, base_zone, alt_zone, initial_zone, members, factual, donor):
    # The estimator only receives the factual states, and the two open-loop command sequences.
    predicted = conditional_predictions(model, initial, factual, exo, base_zone, initial_zone, members)
    results = {}
    for method, reference in (("aligned", (factual, predicted)), ("uncorrected", None),
                              ("shifted", (factual[donor], predicted[donor]))):
        baseline = rollout(model, initial, exo, base_zone, initial_zone, members, reference)
        alternative = rollout(model, initial, exo, alt_zone, initial_zone, members, reference)
        if method == "aligned":
            np.testing.assert_array_equal(baseline, factual)
        diff = violation_minutes(alternative) - violation_minutes(baseline)
        results[method] = (diff, (baseline > model.hi).sum(axis=(1, 2)),
                           (alternative > model.hi).sum(axis=(1, 2)))
    results["zero"] = (np.zeros_like(results["aligned"][0]), None, None)
    return results


def run(root, out, probe=False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e257"))
    from delayed import park

    c = park.choices
    prep = root / "e139/main/prefix108/prepared"
    models = {"raw": c.trial.fast.FastDynamics(prep / "surrogate.pkl"),
              "refit": c.trial.fast.FastDynamics(root / "e198/prefix108/surrogate.pkl")}
    rows, bounds = [], []
    for period in ("early", "late"):
        dates_source = prep if period == "early" else root / "e139/main/prefix148/prepared"
        split, records = c.folds.load_days(dates_source / "data.pkl")
        for seed, target in product((10,) if probe else range(10, 15), models):
            source = "refit" if target == "raw" else "raw"
            base, alt = [archive(root, period, target, seed, scale) for scale in (1000, 900)]
            for key in ("day", "member"):
                np.testing.assert_array_equal(base[key], alt[key])
            dates, members = base["day"], base["member"]
            np.testing.assert_array_equal(np.unique(dates), split["val"][20:])
            samples = [records[d] for d in dates]
            initial = np.stack([s["state"][0] for s in samples])
            initial_zone = np.stack([s["zone"][0] for s in samples])
            exo = np.stack([s["exo"][:-1] for s in samples])
            frac = np.stack([s["frac"][:-1] for s in samples])
            base_zone, alt_zone = frac * base["air"][:, :, None], frac * alt["air"][:, :, None]
            if probe:
                for trace, zones in ((base, base_zone), (alt, alt_zone)):
                    prefix = {key: trace[key][:, :3] for key in ("nh4", "max_do")}
                    factual = known_path(models[target], prefix, initial, exo[:, :3], zones[:, :3], initial_zone, members)
                    source_next = conditional_predictions(models[source], initial, factual, exo[:, :3],
                                                          zones[:, :3], initial_zone, members)
                    restored = rollout(models[source], initial, exo[:, :3], zones[:, :3], initial_zone, members,
                                       reference=(factual, source_next))
                    np.testing.assert_array_equal(restored, factual)
                print(period, target, "both command prefixes and factual closure matched", flush=True)
                continue
            factual = known_path(models[target], base, initial, exo, base_zone, initial_zone, members)
            donor = np.roll(np.arange(len(dates)).reshape(20, 5), 1, axis=0).ravel()
            np.testing.assert_array_equal(members[donor], members)
            assert (dates[donor] != dates).all()
            outputs = estimates(models[source], initial, exo, base_zone, alt_zone, initial_zone, members, factual, donor)
            actual = known_path(models[target], alt, initial, exo, alt_zone, initial_zone, members)
            truth = (violation_minutes(actual) - violation_minutes(factual)).reshape(20, 5, 2).mean(1)
            for method, (effect, base_outside, alt_outside) in outputs.items():
                mean_effect = effect.reshape(20, 5, 2).mean(1)
                for i, date in enumerate(np.unique(dates)):
                    rows.append(dict(period=period, seed=seed, target=target, source=source, method=method, day=date,
                                     true_nh=truth[i, 0], true_do=truth[i, 1], nh=mean_effect[i, 0], do=mean_effect[i, 1]))
                if base_outside is not None:
                    bounds.append(dict(period=period, seed=seed, target=target, source=source, method=method,
                                       n_values=factual.size, base_above=base_outside.sum(), alt_above=alt_outside.sum()))
            print(period, seed, target, "target replays and aligned factual identity verified", flush=True)
    if probe:
        return
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "daily.csv", index=False)
    pd.DataFrame(bounds).to_csv(out / "range.csv", index=False)


def report(out):
    daily = pd.read_csv(out / "daily.csv")
    groups = ["period", "seed", "target", "source", "method"]
    expected = {(period, seed, target, "refit" if target == "raw" else "raw", method)
                for period, seed, target, method in product(("early", "late"), range(10, 15),
                                                            ("raw", "refit"), METHODS)}
    assert set(daily.groupby(groups).groups) == expected
    assert not daily.duplicated(groups + ["day"]).any()
    assert daily.groupby(groups).size().eq(20).all()
    assert daily.groupby("period").day.nunique().eq(20).all()
    values = ["true_nh", "true_do", "nh", "do"]
    assert np.isfinite(daily[values]).all().all()
    assert daily.groupby(groups[:-1] + ["day"])[values[:2]].nunique().eq(1).all().all()
    assert daily.loc[daily.method == "zero", ["nh", "do"]].eq(0).all().all()
    grouped = []
    for key, frame in daily.groupby(groups):
        row = dict(zip(groups, key))
        for name in QUALITY:
            error = frame[name] - frame["true_" + name]
            row["mae_" + name] = error.abs().mean()
            row["bias_" + name] = error.mean()
        grouped.append(row)
    scores = pd.DataFrame(grouped)
    checks = []
    for key, frame in scores.groupby(groups[:-1]):
        indexed = frame.set_index("method")
        row = dict(zip(groups[:-1], key))
        for name in QUALITY:
            err = indexed["mae_" + name]
            row["pass_" + name] = (err.aligned < err.uncorrected and err.aligned <= .9 * err.uncorrected
                                    and err.aligned < err.zero and err.aligned <= .9 * err.zero
                                    and err.aligned < err.shifted)
        row["passed"] = row["pass_nh"] and row["pass_do"]
        checks.append(row)
    scores.to_csv(out / "metrics.csv", index=False)
    verdict = pd.DataFrame(checks)
    verdict.to_csv(out / "verdict.csv", index=False)
    print(verdict.groupby("seed").passed.all())


def toy():
    class Plant:
        def __init__(self, slope):
            self.slope = slope
        def step(self, state, exo, zone, prev, member):
            return state + self.slope * zone

    shape = (2, 3, 1)
    init = np.ones((2, 1)) * 5
    zone = np.ones(shape)
    alt = zone + 1.
    noise = np.array([[[1.], [2.], [.5]], [[-.5], [1.], [.75]]])
    source = Plant(.5)
    members = np.arange(2)
    factual = init[:, None] + np.cumsum(.5 * zone + noise, axis=1)
    predicted = conditional_predictions(source, init, factual, zone, zone, init, np.arange(2))
    def anchored(action):
        return rollout(source, init, zone, action, init, members, reference=(factual, predicted))
    np.testing.assert_array_equal(anchored(zone), factual)
    np.testing.assert_array_equal(anchored(alt), init[:, None] + np.cumsum(.5 * alt + noise, axis=1))
    # A factual residual cannot repair an incorrect intervention slope.
    bad = Plant(.25)
    bad_prediction = conditional_predictions(bad, init, factual, zone, zone, init, np.arange(2))
    biased = rollout(bad, init, zone, alt, init, np.arange(2), (factual, bad_prediction))
    assert not np.allclose(biased, anchored(alt))
    for model in (source, bad):
        with_obs = conditional_predictions(model, init, factual, zone, zone, init, np.arange(2))
        baseline = rollout(model, init, zone, zone, init, np.arange(2), (factual, with_obs))
        np.testing.assert_array_equal(baseline, factual)
    source.hi = np.full(5, 25.)
    start = np.tile(init, (1, 5))
    observed = np.tile(factual, (1, 1, 5))
    ensemble = estimates(source, start, zone, zone, zone, init, members, observed, [1, 0])
    for result, _, _ in ensemble.values():
        np.testing.assert_array_equal(result, np.zeros((2, 2)))
    borders = np.array([[[4., 0., 2., 0., 0.], [4.01, 0., 0., 2.01, 0.]]])
    np.testing.assert_array_equal(violation_minutes(borders), [[15, 15]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("toy", "probe", "run", "report"))
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.stage == "toy":
        toy()
    elif a.stage in ("probe", "run"):
        run(a.root, a.out, probe=a.stage == "probe")
    else:
        report(a.out)
