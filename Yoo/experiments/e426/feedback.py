"""Update joint physical cost weights using the training trajectories reached by the sensor policy."""
import argparse
import importlib.util
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e420"))
import contrast

spec = importlib.util.spec_from_file_location("physical_controller", HERE.parent / "e420" / "controller.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
spec = importlib.util.spec_from_file_location("physical_replays", HERE.parent / "e420" / "verify_replays.py")
verify_replays = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_replays)

prior = contrast.prior
PROJECT = "e426_policy_feedback"
LIMIT = np.array([-.5, 0., 0., .05])
UNIT = np.array([.5, 15., 15., .05])
METHODS = ("uniform", "initial_feedback", "closed_loop")


def prices(weights, base):
    multipliers = weights / UNIT
    physical = multipliers.copy()
    physical[..., 0] *= 100 / base[..., 0]
    return contrast.Prices(multipliers, np.nan, physical.sum(axis=0).ravel())


def violation(values, base):
    difference = values - base
    difference[..., 0] *= 100 / base[..., 0]
    return (difference - LIMIT) / UNIT


def update(weights, gap):
    direction = gap / max(1., np.abs(gap).max())
    next_weights = weights * np.exp(direction)
    return next_weights / next_weights.sum()


def score(gap):
    return max(0., gap.max()), gap[..., 0].max()


def train(cases, keep):
    rows = np.flatnonzero(keep)
    values = [contrast.physical(c.paths[:, rows]) for c in cases.values()]
    neutral = [contrast.physical(c.neutral[rows]) for c in cases.values()]
    base = np.stack([item.mean(axis=0) for item in neutral])
    old = contrast.fit_response(cases, keep, values, contrast.fit_prices(values, neutral, True))
    policies, history = {}, []
    coordinates = np.arange(len(rows))

    def measure(policy):
        means = []
        for c, physical in zip(cases.values(), values):
            mask = contrast.route(policy, c, rows)
            means.append(physical[mask, coordinates].mean(axis=0))
        return violation(np.stack(means), base)

    old_gap = measure(old)
    history.append(dict(method="e420", step=0, chosen=True, max_gap=score(old_gap)[0],
                        worst_saving=.5 - .5 * score(old_gap)[1], gap=json.dumps(old_gap.tolist()), weights=""))
    for method in ("initial_feedback", "closed_loop"):
        weights = np.full(base.shape, 1 / base.size)
        candidates = []
        losses = []
        for step in range(12):
            policy = contrast.fit_response(cases, keep, values, prices(weights, base))
            gap = measure(policy)
            if step == 0:
                if "uniform" in policies:
                    assert controller.snapshot(policy) == controller.snapshot(policies["uniform"])
                policies["uniform"] = policy
                first_gap = gap
            candidates.append(policy)
            losses.append(score(gap))
            history.append(dict(method=method, step=step, chosen=False, max_gap=losses[-1][0],
                                worst_saving=.5 - .5 * losses[-1][1], gap=json.dumps(gap.tolist()),
                                weights=json.dumps(weights.tolist())))
            weights = update(weights, gap if method == "closed_loop" else first_gap)
        best = min(range(len(candidates)), key=losses.__getitem__)
        history[-len(candidates) + best]["chosen"] = True
        policies[method] = candidates[best]
    return policies, old, history


def test():
    base = np.ones((2, 2, 4))
    base[..., 0] = [[10., 20.], [40., 80.]]
    values = base.copy()
    values[..., 0] *= .995
    values[..., 3] += .05
    np.testing.assert_allclose(violation(values, base), 0, atol=1e-12)
    weights = np.ones_like(base) / base.size
    gap = np.zeros_like(base)
    gap[0, 0, 1] = 2
    gap[1, 1, 1] = -2
    new = update(weights, gap)
    np.testing.assert_allclose(new.sum(), 1)
    np.testing.assert_allclose(new[0, 0, 1] / new[1, 1, 1], np.exp(2))
    change = np.arange(8).reshape(2, 4)
    units = prices(new, base).physical_weights
    np.testing.assert_allclose(change.ravel() @ units,
                               ((violation(base + change, base) - violation(base, base)) * new).sum())


def run(root, seed, smoke):
    cases = {w:prior.load(root, seed, "fit", w) for w in prior.pi.WORLDS}
    days = cases["raw"].day
    old_source = root / controller.PROJECT / f"s{seed}"
    frozen = pd.read_csv(old_source / "rules.csv").query('method=="water_air"').set_index(["stage", "fold"])
    study = prior.pi.HistoricalStudy(seed, root / PROJECT)
    hashes = prior.gate.hashes(study.checkpoint)
    metrics, iterations, rules = [], [], []
    for stage in ("fit", "check"):
        evaluation = cases if stage == "fit" else {w:prior.load(root, seed, stage, w) for w in cases}
        test_days = evaluation["raw"].day
        weeks = pd.DatetimeIndex(test_days).to_period("W").astype(str).to_numpy()
        assigned = np.full(len(weeks), -1)
        policies = {name:[] for name in METHODS}
        for idx, fold in enumerate(np.unique(weeks) if stage == "fit" else ["all"]):
            use = weeks == fold if stage == "fit" else np.ones(len(weeks), bool)
            keep = prior.policy.eligible(days, test_days[use], stage == "fit")
            selected, old, history = train(cases, keep)
            expected = json.loads(frozen.loc[(stage, fold), "model"])
            assert json.loads(json.dumps(controller.snapshot(old))) == expected
            for w, c in evaluation.items():
                rows = np.flatnonzero(use)
                mask = contrast.route(old, c, rows)
                with np.load(old_source / f"{stage}_{w}_water_air.npz") as ref:
                    np.testing.assert_array_equal(mask, ref["mask"][rows])
                    np.testing.assert_array_equal(c.paths[mask, rows], ref["trace"][rows])
            if smoke:
                assert not keep.all()
                masked = {w:replace(c, paths=c.paths.copy(), neutral=c.neutral.copy()) for w,c in cases.items()}
                for c in masked.values():
                    c.paths[:, ~keep] = np.nan
                    c.neutral[~keep] = np.nan
                clean, _, alternate = train(masked, keep)
                assert history == alternate
                for name in METHODS:
                    assert controller.snapshot(clean[name]) == controller.snapshot(selected[name])
                for w, c in evaluation.items():
                    controller.replay(study, stage, w, c, [selected["closed_loop"]], np.zeros(len(weeks), int))
                print(seed, "verified fold exclusion, existing policy and live feedback decisions", flush=True)
                return
            assigned[use] = idx
            tag = dict(seed=seed, stage=stage, fold=fold)
            iterations.extend(dict(**tag, **record) for record in history)
            for name, policy in selected.items():
                policies[name].append(policy)
                rules.append(dict(**tag, method=name, model=json.dumps(controller.snapshot(policy), separators=(",", ":"))))
        assert (assigned >= 0).all()
        for w, c in evaluation.items():
            with np.load(root / "e325_overnight" / f"s{seed}" / stage / w / "neutral.npz") as archive:
                for key in ("day", "member"):
                    np.testing.assert_array_equal(archive[key], getattr(c, key))
                neutral = np.stack([archive[k] for k in ("air", "nh4", "max_do")], axis=-1)
                np.testing.assert_array_equal(neutral, c.neutral)
            for name in METHODS:
                trace, mask = controller.replay(study, stage, w, c, policies[name], assigned)
                prior.pi.publish(study.out / f"{stage}_{w}_{name}.npz", day=c.day, member=c.member,
                                 code=c.code, mask=mask, trace=trace)
                for end in prior.capacity.ENDS:
                    base = verify_replays.physical(neutral, end)
                    delta = verify_replays.physical(trace, end) - base
                    saving = -100 * delta[0] / base[0]
                    safe = bool((delta[1:] <= LIMIT[1:] + 1e-9).all())
                    metrics.append(dict(seed=seed, stage=stage, world=w, method=name, end=end, saving_pct=saving,
                                        safe=safe, half=safe and saving >= .5, highs=contrast.COUNTS[mask].sum(),
                                        **dict(zip(verify_replays.MEASURES, delta))))
        print(seed, stage, "verified", flush=True)
    assert hashes == prior.gate.hashes(study.checkpoint)
    for name, records in (("metrics", metrics), ("iterations", iterations), ("rules", rules)):
        pd.DataFrame(records).to_csv(study.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    test()
    if args.seed is not None:
        run(args.root, args.seed, args.smoke)
    else:
        for name in ("metrics", "iterations", "rules"):
            table = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)])
            table.to_csv(HERE / f"{name}.csv", index=False)
            if name == "metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
