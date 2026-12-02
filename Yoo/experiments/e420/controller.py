"""Train and replay the budgeted water-cost controller and its air-only ablation."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

import contrast

prior = contrast.prior
PROJECT = "e420_physical_cost_policy"
METHODS = ("water_air", "air")


def verify():
    # Without a water cost the larger action dominates. With a zero water cap,
    # its fraction cannot exceed one half, as the lower action has headroom of one.
    base = np.ones((1, 2, 4))
    outcomes = np.tile(base, (16, 1, 1, 1))
    outcomes[..., 1] -= 1
    outcomes[1, ..., 0] -= .1
    outcomes[1, ..., 1] += 2
    for water, expected in ((False, 10.), (True, 5.)):
        dual = contrast.fit_prices([outcomes, outcomes], [base, base], water)
        np.testing.assert_allclose(dual.score, expected)
        assert (dual.weights[..., 1].sum() > 0) == water
    outcomes[..., 1] += 5
    assert contrast.fit_prices([outcomes, outcomes], [base, base], True) is None
    # A negative contrast prefers the higher executable flow until the cap is used.
    actions = np.tile([1., 2., 0., 0., 1.], (4, 1))
    obs = np.ones((4, 11))
    prefixes = np.array([0, 1, 2, 3])
    actions[2, 1] = 1
    d = contrast.features(obs, actions, 2, prefixes).shape[-1]
    model = contrast.Ridge(np.zeros(d), np.ones(d), -np.ones(8), np.zeros((d, 8)))
    policy = contrast.Policy(contrast.Prices(np.zeros((2, 2, 4)), 0, np.ones(8)), {2:model})
    np.testing.assert_array_equal(policy.decide(2, prefixes, obs, actions), [1, 1, 0, 0])
    model.intercept[:] = 0
    assert not policy.decide(2, prefixes, obs, actions).any()


def replay(study, stage, world, case, policies, assignments, *, on_start=None, sensor_history=None):
    n = len(case.day)
    prefix = np.zeros(n, int)
    visits = np.zeros((n, 4), int)
    start = np.where(case.code > 0, 12 + 6 * ((case.code - 1) // 3), 120)

    def select(t, obs, log, base, goal, candidate, accepted):
        use = (t == start) & (candidate < base)
        rows = np.flatnonzero((start + 2 <= t) & (t < start + 6))
        if not len(rows):
            return use
        slots = t - start[rows] - 2
        opening = rows[slots == 0]
        if on_start is not None and len(opening):
            assignments[opening] = on_start(t, opening, log)
        node = (1 << slots) - 1 + prefix[rows]
        feasible = np.where(accepted, candidate, base)
        low, high = np.minimum(base, feasible), np.maximum(base, feasible)
        z = study.agent.encoder.zs(study.agent._t(study.agent.obs_normalizer(obs)))
        lr = prior.gate.risk(study.agent, z, low, False)
        hr = prior.gate.risk(study.agent, z, high, False)
        actions = np.column_stack((low, high, lr, hr, base))[rows]
        np.testing.assert_array_equal(actions, case.actions[node, rows])
        measured = obs[rows]
        if sensor_history is not None:
            measured = np.column_stack((measured, sensor_history(t, log, rows, slots)))
        np.testing.assert_array_equal(measured, case.sensors[node, rows])
        for slot in np.unique(slots):
            for pid in np.unique(assignments[rows[slots == slot]]):
                match = (slots == slot) & (assignments[rows] == pid)
                indices = rows[match]
                choice = policies[pid].decide(slot, prefix[indices], measured[match], actions[match])
                prefix[indices] += (1 << slot) * choice
                use[indices] = np.where(choice, candidate[indices] > base[indices], candidate[indices] < base[indices])
                visits[indices, slot] += 1
        return use

    trace, _ = prior.pi.simulate(study, world, study.dates[stage], case.code, "both",
                                 initial_pulse=False, recovery_switch=select)
    np.testing.assert_array_equal(visits, np.repeat((case.code > 0)[:, None], 4, axis=1))
    for pid, policy in enumerate(policies):
        rows = np.flatnonzero(assignments == pid)
        np.testing.assert_array_equal(prefix[rows], contrast.route(policy, case, rows))
    np.testing.assert_array_equal(trace, case.paths[prefix, np.arange(n)])
    return trace, prefix


def audit_predictions(case, policies, ids, choices, tag):
    outcomes = contrast.physical(case.paths)
    records = []
    for slot in range(4):
        width = 1 << slot
        pieces = []
        for pid, policy in enumerate(policies):
            if policy.prices is None:
                continue
            rows = np.flatnonzero(ids == pid)
            prefix = choices[rows] % width
            node = width - 1 + prefix
            actions = case.actions[node, rows]
            active = (actions[:, 1] > actions[:, 0]) & (contrast.COUNTS[prefix] < 2)
            if not active.any():
                continue
            rows, prefix, node = rows[active], prefix[active], node[active]
            x = contrast.features(case.sensors[node, rows], actions[active], slot, prefix)
            estimate = policy.models[slot].predict(x).reshape(-1, 2, 4)
            branches = []
            for decision in (0, 1):
                leaf = prefix + width * decision
                for following in range(slot + 1, 4):
                    step = 1 << following
                    state = step - 1 + leaf
                    high = policy.decide(following, leaf, case.sensors[state, rows], case.actions[state, rows])
                    leaf += step * high
                assert (contrast.COUNTS[leaf] <= 2).all()
                branches.append(leaf)
            actual = outcomes[branches[1], rows] - outcomes[branches[0], rows]
            factual = (choices[rows] & width) != 0
            np.testing.assert_array_equal(np.where(factual, branches[1], branches[0]), choices[rows])
            pieces.append((actual, estimate))
        if not pieces:
            continue
        actual, predicted = [np.concatenate(values) for values in zip(*pieces)]
        for j, end in enumerate(prior.capacity.ENDS):
            for k, measure in enumerate(prior.capacity.report.MEASURES):
                a, p = actual[:, j, k], predicted[:, j, k]
                records.append(dict(**tag, slot=slot + 1, end=end, measure=measure, n=len(a),
                                    actual=a.mean(), estimate=p.mean(), mae=np.abs(a - p).mean(),
                                    same_sign=int((np.sign(a) == np.sign(p)).sum())))
    return records


def snapshot(policy):
    if policy.prices is None:
        return {}
    return dict(weights=policy.prices.weights.tolist(), per_unit=policy.prices.physical_weights.tolist(),
                stages={k:{field:v.tolist() for field,v in vars(model).items()} for k,model in policy.models.items()})


def run(root, seed, smoke):
    cases = {w:prior.load(root, seed, "fit", w) for w in prior.pi.WORLDS}
    days = cases["raw"].day
    np.testing.assert_array_equal(days, cases["refit"].day)
    np.testing.assert_array_equal(cases["raw"].member, cases["refit"].member)
    study = prior.pi.HistoricalStudy(seed, root / PROJECT)
    hashes = prior.gate.hashes(study.checkpoint)
    rules, metrics, diagnostics = [], [], []
    for stage in ("fit", "check"):
        evaluation = cases if stage == "fit" else {w:prior.load(root, seed, stage, w) for w in cases}
        test_days = evaluation["raw"].day
        weeks = pd.DatetimeIndex(test_days).to_period("W").astype(str).to_numpy()
        folds = np.unique(weeks) if stage == "fit" else ["all"]
        for method in METHODS:
            ids = np.full(len(weeks), -1)
            policies = []
            for fold in folds:
                use = weeks == fold if stage == "fit" else np.ones(len(weeks), bool)
                keep = prior.policy.eligible(days, test_days[use], stage == "fit")
                policy = contrast.fit(cases, keep, water=method == "water_air")
                if smoke:
                    corrupted = {w:replace(c, paths=c.paths.copy(), neutral=c.neutral.copy()) for w,c in cases.items()}
                    for c in corrupted.values():
                        c.paths[:, ~keep] = np.nan
                        c.neutral[~keep] = np.nan
                    copy = contrast.fit(corrupted, keep, water=method == "water_air")
                    assert snapshot(policy) == snapshot(copy)
                    assert policy.prices is not None
                    for w,c in evaluation.items():
                        replay(study, stage, w, c, [policy], np.zeros(len(weeks), int))
                    print(seed, "verified fold exclusion, physical duals, two-action cap and live replay", flush=True)
                    return
                ids[use] = len(policies)
                policies.append(policy)
                rules.append(dict(seed=seed, stage=stage, fold=fold, method=method, train_days=len(set(days[keep])),
                                  feasible=policy.prices is not None,
                                  lp_saving=policy.prices.score if policy.prices is not None else None,
                                  model=json.dumps(snapshot(policy), separators=(",", ":"))))
            assert (ids >= 0).all()
            for w,c in evaluation.items():
                trace, prefix = replay(study, stage, w, c, policies, ids)
                prior.pi.publish(study.out / f"{stage}_{w}_{method}.npz", day=c.day, member=c.member,
                                 code=c.code, mask=prefix, trace=trace)
                diagnostics.extend(audit_predictions(c, policies, ids, prefix, dict(seed=seed, stage=stage, method=method, world=w)))
                mean = contrast.physical(trace).mean(axis=0)
                ref = contrast.physical(c.neutral).mean(axis=0)
                for end, delta, base in zip(prior.capacity.ENDS, mean - ref, ref):
                    saving = -100 * delta[0] / base[0]
                    safe = bool((delta[1:] <= prior.capacity.LIMIT[1:] + 1e-9).all())
                    metrics.append(dict(seed=seed, stage=stage, method=method, world=w, end=end,
                                        high_steps=contrast.COUNTS[prefix].sum(), changed=int((prefix > 0).sum()),
                                        saving_pct=saving, safe=safe, half=safe and saving >= .5,
                                        **dict(zip(prior.capacity.report.MEASURES, delta))))
    assert hashes == prior.gate.hashes(study.checkpoint)
    for name, rows in (("rules", rules), ("metrics", metrics), ("diagnostics", diagnostics)):
        pd.DataFrame(rows).to_csv(study.out / f"{name}.csv", index=False)
    print(seed, "verified", flush=True)


def six_conditions(metrics):
    identifiers = ["seed", "world"]
    prior_six = pd.read_csv(contrast.HERE.parent / "e330" / "six_conditions.csv")
    names = prior_six[identifiers + ["prior_pct", "prior_nh"]]
    assert len(names) == 6 and ((names.prior_pct < 0) & (names.prior_nh > 0)).all()
    fixed = pd.read_csv(contrast.HERE.parent / "e414" / "fixed.csv").query("choice == 0").copy()
    fixed["method"] = "fixed_low"
    cols = ["method", "saving_pct", "nh", "do", "mean_nh4", "safe", "half"]
    all_methods = pd.concat([fixed, metrics]).query('stage == "fit" and end == 120')
    selected = names.merge(all_methods[identifiers + cols], on=identifiers, validate="one_to_many")
    assert len(selected) == 18 and not selected.duplicated(identifiers + ["method"]).any()
    selected["recovered_air_nh"] = (selected.saving_pct > 0) & (selected.nh <= 1e-9)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    verify()
    if args.seed is not None:
        run(args.root, args.seed, args.smoke)
    else:
        for name in ("rules", "metrics", "diagnostics"):
            all_rows = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)])
            all_rows.to_csv(contrast.HERE / f"{name}.csv", index=False)
            if name == "metrics":
                six_conditions(all_rows).to_csv(contrast.HERE / "six_conditions.csv", index=False)
                all_rows.groupby(["method", "seed", "stage"]).half.all().to_csv(contrast.HERE / "by_seed.csv")
