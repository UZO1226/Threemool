"""Isolate the first delivered high flow from all decisions after it."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e421"))
import veto

capacity = veto.prior.capacity


def candidates(available, offers, factual):
    rows = np.arange(len(factual))
    first = factual & -factual
    first_free = [factual, np.zeros_like(first)]
    second_free = [factual, first]
    for slot in range(4):
        bit = 1 << slot
        # Prescribe the first real high now and then run the frozen feedback policy.
        mask = bit * available[bit - 1].astype(int)
        for later in range(slot + 1, 4):
            step = 1 << later
            mask += step * ((mask != 0) & offers[step - 1 + mask, rows])
        first_free.append(mask)
        # Keep the recorded first high, then prescribe at most one later high.
        prefix = first & (bit - 1)
        can_raise = (prefix != 0) & available[bit - 1 + prefix, rows]
        second_free.append(first + bit * can_raise)
    return {"first_free": np.stack(first_free), "second_free": np.stack(second_free)}


def check_menus(case, offers, menus, factual):
    possible = veto.executable(case)
    for mask in range(16):
        eligible = possible[mask] & (mask.bit_count() <= 2)
        first = mask & -mask
        follows_policy = np.ones(len(factual), bool)
        for bit in (1, 2, 4, 8):
            if first and bit > first:
                node = bit - 1 + (mask & (bit - 1))
                follows_policy &= offers[node] == bool(bit & mask)
        expected = {"first_free": eligible & follows_policy,
                    "second_free": eligible & (first == (factual & -factual))}
        for method, table in menus.items():
            np.testing.assert_array_equal((table == mask).any(axis=0), expected[method])


def run(root, seed, stage, records):
    source = root / "e420_physical_cost_policy" / f"s{seed}"
    rules = pd.read_csv(source / "rules.csv").query('method=="water_air" and stage==@stage')
    cases = {w: veto.prior.load(root, seed, stage, w) for w in veto.prior.pi.WORLDS}
    rows = np.arange(len(cases["raw"].day))
    menus, costs, neutral = {}, {}, {}
    for w, case in cases.items():
        for key in ("day", "member", "code"):
            np.testing.assert_array_equal(getattr(case, key), getattr(cases["raw"], key))
        offers = veto.node_offers(case, rules, stage)
        factual = veto.enumerate_permissions(offers)[-1]
        with np.load(source / f"{stage}_{w}_water_air.npz") as f:
            np.testing.assert_array_equal(factual, f["mask"])
            np.testing.assert_array_equal(case.paths[factual, rows], f["trace"])
        available = case.actions[:, :, 1] > case.actions[:, :, 0]
        menus[w] = candidates(available, offers, factual)
        check_menus(case, offers, menus[w], factual)
        neutral[w] = veto.contrast.physical(case.neutral).mean(axis=0)
        costs[w] = capacity.contributions(case.paths, case.neutral)

    for method in ("first_free", "second_free"):
        for group, worlds in (("paired", tuple(cases)), ("raw", ("raw",)), ("refit", ("refit",))):
            tag = dict(seed=seed, stage=stage, method=method, group=group)
            data = np.concatenate([costs[w][rows[:, None], menus[w][method].T] for w in worlds], axis=2)
            plan = veto.requirements.exceptions.minimum(data)
            records["bounds"].append(dict(**tag, feasible=plan is not None,
                                          changes=None if plan is None else np.count_nonzero(plan)))
            if plan is None:
                continue
            changed = np.zeros(len(rows), bool)
            for w in worlds:
                case = cases[w]
                table = menus[w][method]
                masks = table[plan, rows]
                changed |= masks != table[0]
                for r in np.flatnonzero(plan):
                    records["witness"].append(dict(**tag, world=w, day=case.day[r], member=case.member[r],
                                                   choice=plan[r], original=table[0, r], selected=masks[r]))
                measured = veto.contrast.physical(case.paths[masks, rows]).mean(axis=0)
                for j, end in enumerate(capacity.ENDS):
                    stats = veto.stats(measured[j], neutral[w][j])
                    assert stats["half"]
                    records["metrics"].append(dict(**tag, world=w, end=end, **stats))
            np.testing.assert_array_equal(changed, plan != 0)
    print(seed, stage, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    # The original first high at slot zero is followed by no high. Delaying the
    # first until slot one makes the feedback rule supply again at slot two.
    available = np.ones((15, 1), bool)
    offers = np.zeros_like(available)
    offers[[0, 5]] = True
    menus = candidates(available, offers, np.array([1]))
    assert menus["first_free"][:, 0].tolist() == [1, 0, 1, 6, 4, 8]
    assert menus["second_free"][:, 0].tolist() == [1, 1, 1, 3, 5, 9]
    records = {key: [] for key in ("bounds", "witness", "metrics")}
    for seed, stage in ([(10, "fit")] if args.smoke else product(range(10, 15), ("fit", "check"))):
        run(args.root, seed, stage, records)
    if not args.smoke:
        for key, entries in records.items():
            pd.DataFrame(entries).to_csv(HERE / f"{key}.csv", index=False)
        bounds = pd.DataFrame(records["bounds"])
        stages = bounds.pivot(index=["seed", "method", "stage"], columns="group", values="feasible")
        stages["independent"] = stages.raw & stages.refit
        assert (~stages.paired | stages.independent).all()
        stages.groupby(["seed", "method"])[["paired", "independent"]].all().to_csv(HERE / "by_seed.csv")
