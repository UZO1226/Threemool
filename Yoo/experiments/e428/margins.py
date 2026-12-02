"""Enumerate joint threshold choices on a frozen four-step sensor policy."""
import argparse
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e421"))
import veto

contrast = veto.contrast
prior = veto.prior
GRID = np.array(list(product(range(6), repeat=4)))
ROWS = np.arange(len(GRID))
COMMON = (GRID == GRID[:, :1]).all(axis=1)


def margin(policy, case, slot, prefix, rows):
    node = (1 << slot) - 1 + prefix
    features = contrast.features(case.sensors[node, rows], case.actions[node, rows], slot, np.full(len(rows), prefix))
    estimate = policy.models[slot].predict(features)
    return (estimate * policy.prices.physical_weights).sum(axis=1)


def thresholds(policy, cases, keep, slot):
    samples = []
    for case in cases.values():
        for prefix in range(1 << slot):
            node = (1 << slot) - 1 + prefix
            valid = contrast.reachable(case.actions, slot, prefix) & keep
            valid &= case.actions[node, :, 1] > case.actions[node, :, 0]
            rows = np.flatnonzero(valid)
            if len(rows):
                samples.append(margin(policy, case, slot, prefix, rows))
    observed = np.concatenate(samples) if samples else np.array([])
    quantiles = np.quantile(observed, [.25,.5,.75]) if len(observed) else np.zeros(3)
    return np.r_[-np.inf, 0., quantiles, np.inf], len(observed)


def roll(offers):
    rows = np.arange(offers.shape[-1])
    masks = np.zeros((len(GRID), len(rows)), int)
    for slot in range(4):
        bit = 1 << slot
        masks += bit * offers[GRID[:, slot, None], bit - 1 + masks, rows]
    assert (contrast.COUNTS[masks] <= 2).all()
    # Independently check that each terminal mask follows every decision at the
    # states that would be reached on that mask, including negative decisions.
    for leaf in contrast.ALLOWED:
        match = np.ones_like(masks, bool)
        for slot in range(4):
            bit = 1 << slot
            node = bit - 1 + (leaf % bit)
            match &= offers[GRID[:, slot, None], node, rows] == bool(leaf & bit)
        np.testing.assert_array_equal(match, masks == leaf)
    return masks


def run(root, seed, stage, records):
    training = {w:prior.load(root, seed, "fit", w) for w in prior.pi.WORLDS}
    cases = training if stage == "fit" else {w:prior.load(root, seed, stage, w) for w in training}
    source = root / "e420_physical_cost_policy" / f"s{seed}"
    rules = pd.read_csv(source / "rules.csv").query('method=="water_air" and stage==@stage')
    factual = pd.read_csv(source / "metrics.csv").query('method=="water_air" and stage==@stage').set_index(["world", "end"])
    fixed = pd.read_csv(HERE.parent / "e414" / "fixed.csv").query("choice==0 and seed==@seed and stage==@stage").set_index(["world", "end"])
    day = cases["raw"].day
    rows = np.arange(len(day))
    weeks = pd.DatetimeIndex(day).to_period("W").astype(str).to_numpy()
    offers = {w:np.zeros((6,15,len(day)), bool) for w in cases}
    visits = np.zeros(len(day), int)
    for entry in rules.itertuples():
        policy = veto.decode(json.loads(entry.model))
        assert policy.prices is not None
        use = weeks == entry.fold if stage == "fit" else np.ones(len(day), bool)
        active = np.flatnonzero(use)
        visits[use] += 1
        keep = prior.policy.eligible(training["raw"].day, day[use], stage == "fit")
        for slot in range(4):
            cut, n = thresholds(policy, training, keep, slot)
            records["thresholds"].append(dict(seed=seed, stage=stage, fold=entry.fold, slot=slot,
                                               training_nodes=n, q25=cut[2], q50=cut[3], q75=cut[4]))
            for w, case in cases.items():
                np.testing.assert_array_equal(case.day, day)
                np.testing.assert_array_equal(case.member, cases["raw"].member)
                for prefix in range(1 << slot):
                    node = (1 << slot) - 1 + prefix
                    can = (case.actions[node, active, 1] > case.actions[node, active, 0]) & (prefix.bit_count() < 2)
                    cost = margin(policy, case, slot, prefix, active)
                    assert np.isfinite(cost[can]).all()
                    offers[w][:, node, active] = can & (cost < cut[:, None])
    np.testing.assert_array_equal(visits, np.ones_like(visits))
    safe = np.ones(len(GRID), bool)
    worst = np.full(len(GRID), np.inf)
    smallest = np.full(len(GRID), np.inf)
    names = prior.capacity.report.MEASURES
    default = int(np.flatnonzero((GRID==1).all(axis=1))[0])
    physical = {}
    for w,c in cases.items():
        masks = roll(offers[w])
        assert not masks[0].any()
        with np.load(source / f"{stage}_{w}_water_air.npz") as f:
            np.testing.assert_array_equal(masks[default], f["mask"])
            np.testing.assert_array_equal(c.paths[masks[default], rows], f["trace"])
        values = contrast.physical(c.paths)
        base = contrast.physical(c.neutral).mean(axis=0)
        mean = values[masks, rows].mean(axis=1)
        delta = mean - base
        saving = -100 * delta[...,0] / base[:,0]
        good = (delta[...,1:] <= prior.capacity.LIMIT[1:]+1e-9).all(axis=(1,2))
        safe &= good
        worst = np.minimum(worst, saving.min(axis=1))
        smallest = np.minimum(smallest, -np.max(delta[...,1:] - prior.capacity.LIMIT[1:], axis=(1,2)))
        physical[w] = (delta, saving)
        for k, reference in ((0,fixed), (default,factual)):
            for j,end in enumerate(prior.capacity.ENDS):
                np.testing.assert_allclose(delta[k,j], reference.loc[(w,end),names].to_numpy(float), atol=1e-8, rtol=0)
    np.testing.assert_array_equal(safe, smallest >= -1e-9)
    half = safe & (worst >= .5-1e-9)
    for g, profile in enumerate(GRID):
        records["profiles"].append(dict(seed=seed, stage=stage, profile=g, common=COMMON[g],
                                        slots=" ".join(map(str,profile)), safe=safe[g], worst_saving=worst[g], half=half[g]))
    for family, subset in (("common", COMMON), ("separate", np.ones(len(GRID), bool))):
        ids = ROWS[subset & safe]
        best = ids[np.argmax(worst[ids])] if len(ids) else None
        records["bounds"].append(dict(seed=seed, stage=stage, family=family, safe=len(ids),
                                      half=int(half[subset].sum()), best=best,
                                      worst_saving=worst[best] if best is not None else None))
        if best is not None:
            for w,(delta,saving) in physical.items():
                for j,end in enumerate(prior.capacity.ENDS):
                    records["witness"].append(dict(seed=seed, stage=stage, family=family, profile=best,
                                                   world=w, end=end, saving_pct=saving[best,j],
                                                   **dict(zip(names, delta[best,j]))))
    print(seed, stage, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    records = {name:[] for name in ("profiles", "bounds", "witness", "thresholds")}
    for seed, stage in ([(10, "fit")] if args.smoke else product(range(10,15), ("fit","check"))):
        run(args.root, seed, stage, records)
    if not args.smoke:
        for name, data in records.items():
            pd.DataFrame(data).to_csv(HERE / f"{name}.csv", index=False)
        table = pd.DataFrame(records["profiles"])
        seeds = []
        for seed in range(10,15):
            for family, keep in (("common",table.common), ("separate",np.ones(len(table),bool))):
                part = table[(table.seed == seed) & keep]
                success = part.pivot(index="profile",columns="stage",values="half")
                seeds.append(dict(seed=seed,family=family,fit=success.fit.any(),check=success.check.any(),
                                  separate_periods=success.any(axis=0).all(), common_profiles=success.all(axis=1).sum()))
        pd.DataFrame(seeds).to_csv(HERE / "by_seed.csv", index=False)
