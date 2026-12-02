"""Keep each plant's physical cost multipliers paired with its own action response."""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("flow_feedback", HERE.parent / "e426" / "feedback.py")
feedback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feedback)
contrast = feedback.contrast
controller = feedback.controller
prior = contrast.prior

PROJECT = "e427_paired_cost_targets"
METHODS = ("paired", "swapped")


def factors(per_plant):
    total = per_plant.sum(axis=0)
    return np.divide(2 * per_plant, total, out=np.ones_like(per_plant), where=total > 0)


def train(cases, keep):
    values = [contrast.physical(c.paths[:, keep]) for c in cases.values()]
    bases = [contrast.physical(c.neutral[keep]) for c in cases.values()]
    prices = contrast.fit_prices(values, bases, True)
    pooled = contrast.fit_response(cases, keep, values, prices)
    if prices is None:
        return {name: pooled for name in METHODS}, pooled, None
    per_plant = prices.weights.copy()
    for w, base in enumerate(bases):
        per_plant[w, :, 0] *= 100 / base[..., 0].mean(axis=0)
    np.testing.assert_allclose(per_plant.sum(axis=0).ravel(), prices.physical_weights, atol=1e-12)
    scale = factors(per_plant)
    np.testing.assert_allclose(scale.mean(axis=0), 1)
    np.testing.assert_allclose(scale * prices.physical_weights.reshape(2, 4), 2 * per_plant)
    policies = {name:contrast.fit_response(cases, keep, values, prices, target_factors=adjustment)
                for name, adjustment in (("paired", scale), ("swapped", scale[::-1]))}
    return policies, pooled, scale


def test():
    weights = np.array([[[1., 0.]], [[0., 0.]]])
    delta = np.array([[[-2., 10.]], [[2., 10.]]])
    scale = factors(weights)
    for factor, result in ((1., 0.), (scale, -2.), (scale[::-1], 2.)):
        scalar = (delta * factor * weights.sum(axis=0)).sum(axis=-1).mean()
        np.testing.assert_allclose(scalar, result)
    np.testing.assert_array_equal(factors(np.ones_like(weights)), np.ones_like(weights))


def run(root, seed, smoke):
    cases = {w:prior.load(root, seed, "fit", w) for w in prior.pi.WORLDS}
    days = cases["raw"].day
    source = root / controller.PROJECT / f"s{seed}"
    old_rules = pd.read_csv(source / "rules.csv").query('method=="water_air"').set_index(["stage", "fold"])
    study = prior.pi.HistoricalStudy(seed, root / PROJECT)
    hashes = prior.gate.hashes(study.checkpoint)
    rules, metrics = [], []
    for stage in ("fit", "check"):
        evaluation = cases if stage == "fit" else {w:prior.load(root, seed, stage, w) for w in cases}
        test_days = evaluation["raw"].day
        weeks = pd.DatetimeIndex(test_days).to_period("W").astype(str).to_numpy()
        policies = {name:[] for name in METHODS}
        assignment = np.full(len(weeks), -1)
        for index, fold in enumerate(np.unique(weeks) if stage == "fit" else ["all"]):
            use = weeks == fold if stage == "fit" else np.ones(len(weeks), bool)
            keep = prior.policy.eligible(days, test_days[use], stage == "fit")
            chosen, pooled, weights = train(cases, keep)
            assert json.loads(json.dumps(controller.snapshot(pooled))) == json.loads(old_rules.loc[(stage, fold), "model"])
            for w, c in evaluation.items():
                rows = np.flatnonzero(use)
                original = contrast.route(pooled, c, rows)
                with np.load(source / f"{stage}_{w}_water_air.npz") as ref:
                    np.testing.assert_array_equal(original, ref["mask"][rows])
                    np.testing.assert_array_equal(c.paths[original, rows], ref["trace"][rows])
            if smoke:
                assert weights is not None and not keep.all()
                values = [contrast.physical(c.paths[:, keep]) for c in cases.values()]
                ones = contrast.fit_response(cases, keep, values, pooled.prices, target_factors=np.ones_like(weights))
                assert controller.snapshot(ones) == controller.snapshot(pooled)
                corrupt = {w:replace(c, paths=c.paths.copy(), neutral=c.neutral.copy()) for w,c in cases.items()}
                for c in corrupt.values():
                    c.paths[:, ~keep] = np.nan
                    c.neutral[~keep] = np.nan
                new, _, ratios = train(corrupt, keep)
                np.testing.assert_array_equal(ratios, weights)
                for name in METHODS:
                    assert controller.snapshot(new[name]) == controller.snapshot(chosen[name])
                for w,c in evaluation.items():
                    controller.replay(study, stage, w, c, [chosen["paired"]], np.zeros(len(weeks), int))
                print(seed, "verified training isolation, equal scaling identity and online execution", flush=True)
                return
            assignment[use] = index
            for name in METHODS:
                policies[name].append(chosen[name])
                rules.append(dict(seed=seed, stage=stage, fold=fold, method=name,
                                  factors=json.dumps((weights if name == "paired" else weights[::-1]).tolist()) if weights is not None else "",
                                  model=json.dumps(controller.snapshot(chosen[name]), separators=(",", ":"))))
        assert (assignment >= 0).all()
        for w,c in evaluation.items():
            with np.load(source / f"{stage}_{w}_water_air.npz") as ref:
                original = ref["mask"]
                old_trace = ref["trace"]
            for name in METHODS:
                trace, mask = controller.replay(study, stage, w, c, policies[name], assignment)
                prior.pi.publish(study.out / f"{stage}_{w}_{name}.npz", day=c.day, member=c.member,
                                 code=c.code, mask=mask, trace=trace)
                np.testing.assert_array_equal(mask != original, (trace != old_trace).any(axis=(1,2)))
                for end in prior.capacity.ENDS:
                    base = feedback.verify_replays.physical(c.neutral, end)
                    delta = feedback.verify_replays.physical(trace, end) - base
                    saving = -100*delta[0]/base[0]
                    safe = bool((delta[1:] <= feedback.LIMIT[1:] + 1e-9).all())
                    metrics.append(dict(seed=seed, stage=stage, world=w, method=name, end=end, saving_pct=saving,
                                        safe=safe, half=safe and saving >= .5, changed=int((mask != original).sum()),
                                        **dict(zip(feedback.verify_replays.MEASURES, delta))))
        print(seed, stage, "verified", flush=True)
    assert hashes == prior.gate.hashes(study.checkpoint)
    for name, records in (("rules", rules), ("metrics", metrics)):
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
        for name in ("metrics", "rules"):
            table = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)])
            table.to_csv(HERE / f"{name}.csv", index=False)
            if name == "metrics":
                table.groupby(["seed", "method", "stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
                old = pd.read_csv(HERE.parent / "e420" / "six_conditions.csv").query('method=="water_air"')
                verdict = pd.concat([controller.six_conditions(table), old], ignore_index=True)
                assert len(verdict) == 24 and not verdict.duplicated(["seed", "world", "method"]).any()
                verdict.to_csv(HERE / "six_conditions.csv", index=False)
        archive = args.root / PROJECT
        files = sorted(archive.glob("s*/*.npz"))
        assert len(files) == 40
        (HERE / "trajectories.sha256").write_text("".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(archive)}\n" for path in files))
