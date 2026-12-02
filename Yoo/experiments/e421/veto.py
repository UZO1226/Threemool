"""Retrospectively veto executable flow proposals and permute their recipients within day."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e420"))
sys.path.insert(0, str(HERE.parent / "e417"))
import contrast
import requirements

prior = contrast.prior
PROJECT = "e421_proposal_veto"
TABLES = ("bounds", "metrics", "witness", "permutations", "routes")


def decode(model):
    if not model:
        return contrast.Policy(None, {})
    prices = contrast.Prices(np.array(model["weights"]), np.nan, np.array(model["per_unit"]))
    stages = {int(slot):contrast.Ridge(**{k:np.array(v) for k,v in spec.items()})
              for slot,spec in model["stages"].items()}
    return contrast.Policy(prices, stages)


def enumerate_permissions(proposals):
    n = proposals.shape[1]
    rows = np.arange(n)
    prefix = np.zeros((16, n), int)
    permissions = np.arange(16)[:, None]
    for slot in range(4):
        bit = 1 << slot
        node = bit - 1 + prefix
        prefix += bit * (((permissions & bit) != 0) & proposals[node, rows])
    assert not prefix[0].any() and (contrast.COUNTS[prefix] <= 2).all()
    return prefix


def node_offers(case, rules, stage):
    proposals = np.zeros(case.actions.shape[:2], bool)
    weeks = pd.DatetimeIndex(case.day).to_period("W").astype(str).to_numpy()
    assigned = np.zeros(len(weeks), int)
    for row in rules.itertuples():
        rows = np.flatnonzero(weeks == row.fold if stage == "fit" else np.ones(len(weeks), bool))
        assigned[rows] += 1
        policy = decode(json.loads(row.model))
        for slot in range(4):
            width = 1 << slot
            for p in range(width):
                node = width - 1 + p
                proposals[node, rows] = policy.decide(slot, np.full(len(rows), p), case.sensors[node, rows],
                                                      case.actions[node, rows])
    np.testing.assert_array_equal(assigned, np.ones(len(weeks), int))
    return proposals


def closed_loop(case, rules, stage):
    proposals = node_offers(case, rules, stage)
    paths = enumerate_permissions(proposals)
    # Independently inspect all supply sequences. Each executed high-flow choice
    # must be proposed at the node actually reached by that sequence.
    for mask in range(16):
        eligible = np.ones(len(case.day), bool)
        for slot in range(4):
            bit = 1 << slot
            if mask & bit:
                eligible &= proposals[bit - 1 + (mask & (bit - 1))]
        np.testing.assert_array_equal((paths == mask).any(axis=0), eligible)
    return paths


def executable(case):
    ok = np.ones((16, len(case.day)), bool)
    for mask in range(1, 16):
        for slot in range(4):
            bit = 1 << slot
            if mask & bit:
                node = bit - 1 + (mask & (bit - 1))
                ok[mask] &= case.actions[node, :, 1] > case.actions[node, :, 0]
    return ok


def permute_day(masks, allowed, rows):
    orders = np.array(list(permutations(rows)), dtype=int)
    candidates = {w:m[orders] for w,m in masks.items()}
    use = np.ones(len(orders), bool)
    for w, choice in candidates.items():
        use &= allowed[w][choice, rows].all(axis=1)
    assert use[0] and all(np.array_equal(c[0], masks[w][rows]) for w,c in candidates.items())
    return {w:c[use] for w,c in candidates.items()}


def stats(mean, base):
    delta = mean - base
    saving = -100 * delta[0] / base[0]
    safe = bool((delta[1:] <= prior.capacity.LIMIT[1:] + 1e-9).all())
    return dict(saving_pct=saving, safe=safe, half=safe and saving >= .5-1e-9,
                **dict(zip(prior.capacity.report.MEASURES, delta)))


def test():
    offers = np.zeros((15, 1), bool)
    offers[[0, 1]] = True
    leaves = enumerate_permissions(offers)
    assert leaves[15, 0] == 1 and leaves[2, 0] == 2 and leaves[0, 0] == 0
    names = ("raw", "refit")
    masks = {w:np.array([1, 0, 0]) for w in names}
    allowed = {w:np.ones((2, 3), bool) for w in names}
    allowed["refit"][1, 1] = False
    shuffled = permute_day(masks, allowed, np.arange(3))
    np.testing.assert_array_equal(shuffled["raw"], shuffled["refit"])
    assert len(shuffled["raw"]) == 4
    np.testing.assert_array_equal(shuffled["raw"].mean(axis=0), [.5, 0, .5])


def run(root, seed, stage):
    source = root / "e420_physical_cost_policy" / f"s{seed}"
    rules = pd.read_csv(source / "rules.csv").query('method=="water_air" and stage==@stage')
    factual = pd.read_csv(source / "metrics.csv").query('method=="water_air" and stage==@stage').set_index(["world", "end"])
    old = pd.read_csv(root / requirements.PROJECT / f"s{seed}" / stage / "bounds.csv").query('k==2').set_index("group")
    cases = {w:prior.load(root, seed, stage, w) for w in prior.pi.WORLDS}
    day, member = cases["raw"].day, cases["raw"].member
    rows = np.arange(len(day))
    for key in ("day", "member", "code"):
        np.testing.assert_array_equal(getattr(cases["raw"], key), getattr(cases["refit"], key))
    tag = dict(seed=seed, stage=stage)
    result = {table:[] for table in TABLES}
    starts, leaves, values, neutral, costs, allowed, masks = {}, {}, {}, {}, {}, {}, {}
    for w, case in cases.items():
        leaves[w] = closed_loop(case, rules, stage)
        masks[w] = leaves[w][-1]
        with np.load(source / f"{stage}_{w}_water_air.npz") as f:
            np.testing.assert_array_equal(masks[w], f["mask"])
            np.testing.assert_array_equal(case.paths[masks[w], rows], f["trace"])
        allowed[w] = executable(case)
        assert allowed[w][leaves[w], rows].all()
        values[w] = contrast.physical(case.paths)
        neutral[w] = contrast.physical(case.neutral).mean(axis=0)
        starts[w] = values[w][0]
        costs[w] = prior.capacity.contributions(case.paths, case.neutral)
        diff = values[w][masks[w], rows] - starts[w]
        for i in rows:
            for j, end in enumerate(prior.capacity.ENDS):
                result["routes"].append(dict(**tag, world=w, day=day[i], member=member[i], end=end, mask=masks[w][i],
                                             **dict(zip(prior.capacity.report.MEASURES, diff[i, j]))))
    expected = {w:np.zeros_like(starts[w]) for w in cases}
    for date in np.unique(day):
        indices = np.flatnonzero(day == date)
        assert len(indices) == 5
        permitted = permute_day(masks, allowed, indices)
        combined = np.column_stack(list(permitted.values()))
        result["permutations"].append(dict(**tag, day=date, permutations=len(combined),
                                           distinct=len(np.unique(combined, axis=0))))
        for w, candidates in permitted.items():
            expected[w][indices] = values[w][candidates, indices].mean(axis=0)
    for w in cases:
        policies = dict(fixed_low=starts[w], controller=values[w][masks[w], rows], matched_random=expected[w])
        for method, sample in policies.items():
            for j, end in enumerate(prior.capacity.ENDS):
                measured = stats(sample.mean(axis=0)[j], neutral[w][j])
                if method == "controller":
                    np.testing.assert_allclose([measured[k] for k in ("saving_pct", *prior.capacity.report.MEASURES)],
                                               factual.loc[(w, end), ["saving_pct", *prior.capacity.report.MEASURES]].to_numpy(float),
                                               atol=1e-8, rtol=0)
                result["metrics"].append(dict(**tag, group="observed", method=method, world=w, end=end, **measured))

    for group, worlds in (("paired", tuple(cases)), ("raw", ("raw",)), ("refit", ("refit",))):
        previous = np.inf
        for method, ids in (("whole", [0, 15]), ("steps", list(range(16)))):
            data = np.concatenate([costs[w][rows[:, None], leaves[w][ids].T] for w in worlds], axis=2)
            indices = requirements.exceptions.minimum(data)
            changes = np.inf if indices is None else int(np.count_nonzero(indices))
            assert changes <= previous
            previous = changes
            if group != "paired":
                assert changes >= (old.loc[group, "changes"] if old.loc[group, "feasible"] else np.inf)
            result["bounds"].append(dict(**tag, group=group, method=method, feasible=indices is not None,
                                         changes=int(changes) if np.isfinite(changes) else None))
            if indices is None:
                continue
            policy = np.array(ids)[indices]
            for w in worlds:
                selected = leaves[w][policy, rows]
                for i in np.flatnonzero(policy):
                    result["witness"].append(dict(**tag, group=group, method=method, world=w, day=day[i],
                                                  member=member[i], permission=policy[i], actual=selected[i]))
                outcomes = values[w][selected, rows].mean(axis=0)
                for j, end in enumerate(prior.capacity.ENDS):
                    measured = stats(outcomes[j], neutral[w][j])
                    assert measured["half"]
                    result["metrics"].append(dict(**tag, group=group, method=method, world=w, end=end, **measured))
    dest = root / PROJECT / f"s{seed}" / stage
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in result.items():
        cols = ["seed","stage","group","method","world","day","member","permission","actual"] if name == "witness" else None
        pd.DataFrame(records, columns=cols).to_csv(dest / f"{name}.csv", index=False)
    print(seed, stage, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--stage", choices=("fit", "check"))
    args = p.parse_args()
    test()
    if args.seed is None:
        for name in TABLES:
            table = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / t / f"{name}.csv")
                               for s in range(10, 15) for t in ("fit", "check")])
            table.to_csv(HERE / f"{name}.csv", index=False)
            if name == "bounds":
                both = table.pivot(index=["seed", "stage", "method"], columns="group", values="feasible")
                both["free"] = both.raw & both.refit
                assert (~both.paired | both.free).all()
                both.groupby(["seed", "method"])[["paired", "free"]].all().to_csv(HERE / "by_seed.csv")
    elif args.stage is None:
        p.error("a seed requires a stage")
    else:
        run(args.root, args.seed, args.stage)
