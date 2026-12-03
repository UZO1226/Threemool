"""Measure how far an operating first-response plan must change to meet the physical targets."""
import argparse
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e504"))
import daily

info = daily.info
WORLDS = daily.suffix.WORLDS
MODES = ("parent", "late", "raise", "one", "two")
COUNTS = np.array([m.bit_count() for m in range(16)])


def tables(plan, available=(1, 2, 3)):
    allowed_bits = sum(1 << t for t in available)
    choices = [plan]
    result = {"parent": np.stack(choices, axis=1)}
    for t in available:
        bit = 1 << t
        choices.append(np.where(COUNTS[plan % bit] == 2, plan | bit, plan))
    result["late"] = np.stack(choices, axis=1)
    for t in available:
        choices.append(plan | (1 << t))
    result["raise"] = np.stack(choices, axis=1)
    for size, mode in ((1, "one"), (2, "two")):
        for slots in combinations(available, size):
            for actions in product(("low", "high", "flip"), repeat=size):
                edited = plan.copy()
                for t, how in zip(slots, actions):
                    bit = 1 << t
                    if how == "low":
                        edited &= ~bit
                    elif how == "high":
                        edited |= bit
                    else:
                        edited ^= bit
                choices.append(np.where(COUNTS[edited] <= 3, edited, plan))
        result[mode] = np.stack(choices, axis=1)
        for r, mask in enumerate(plan):
            expected = {m for m in range(16) if m%2 == mask%2 and int(m).bit_count() <= 3
                        and (int(m ^ mask) & ~allowed_bits) == 0 and int(m ^ mask).bit_count() <= size}
            assert set(result[mode][r]) == expected
    return result


def solve(cases, menus, mode, units):
    day = cases[units[0]][0]
    original = [menus[i][mode] for i in units]
    _, ix = np.unique(np.concatenate(original, axis=0).T, axis=0, return_index=True)
    ix = np.sort(ix)
    masks = [m[:, ix] for m in original]
    rows = np.arange(len(day))
    effect = np.concatenate([cases[i][4][rows[:, None], m] for i, m in zip(units, masks)], axis=2)
    # Date exceptions are bounded tightly in daily.solve. Their minimum is zero when
    # every start date can simultaneously meet its water limits.
    answer = daily.solve(effect, day, [1, 2, 3], np.zeros(len(np.unique(day))))
    return answer, masks, ix, effect


def run(root, seed, stage):
    cases, menus = [], []
    results, witness = [], []
    saved = pd.read_csv(HERE.parent / "e500" / "metrics.csv").query(
        "seed==@seed and stage==@stage and method=='observed'").set_index(["world", "end"])
    for world in WORLDS:
        c = info.read(root, seed, stage, world, masks=np.arange(16))
        with np.load(root / "e500_replan_after_first_delivery" / f"s{seed}" / f"{stage}_{world}_observed.npz") as f:
            p = f["mask"]
            day, member, code = c[:3]
            rows = np.arange(len(day))
            for k, ref in (("day", day), ("member", member), ("trace", c[5][p, rows])):
                np.testing.assert_array_equal(f[k], ref)
        v = tables(p)
        for r in rows:
            for m in np.unique(v["two"][r]):
                if m == p[r]:
                    continue
                changed = int(m ^ p[r])
                first = (changed & -changed).bit_length()-1
                assert first >= 1
                until = 14+6*((code[r]-1)//3)+first if code[r] else 120
                np.testing.assert_array_equal(c[5][m, r, :until], c[5][p[r], r, :until])
        for ei, end in enumerate((95, 120)):
            vals = c[4][rows, p, ei].sum(0)
            np.testing.assert_allclose([-vals[0], *vals[1:]], saved.loc[world, end][
                ["saving_pct","nh","do","mean_nh"]].to_numpy(float), rtol=0, atol=1e-8)
        cases.append(c)
        menus.append(v)
    for x, y in zip(cases[0][:3], cases[1][:3]):
        np.testing.assert_array_equal(x, y)
    flags = {}
    for mode in MODES:
        for label, units in (("paired", (0, 1)), ("raw", (0,)), ("refit", (1,))):
            sol, options, original_idx, effects = solve(cases, menus, mode, units)
            minimum = int(sol[1].sum()) if sol is not None else np.inf
            flags[mode, label] = minimum
            tag = dict(seed=seed, stage=stage, mode=mode, scope=label)
            results.append(dict(**tag, period=sol is not None, all_dates=minimum == 0,
                                exceptions=minimum if np.isfinite(minimum) else None))
            if sol is None:
                continue
            choice, marked = sol
            bad = np.zeros(len(np.unique(day)), bool)
            for i, wi in enumerate(units):
                c = cases[wi]
                pick = options[i][rows, choice]
                trace = c[5][pick, rows]
                for r in rows:
                    witness.append(dict(**tag, world=WORLDS[wi], day=day[r], member=member[r],
                                        original=menus[wi]["parent"][r,0], mask=pick[r], instruction=original_idx[choice[r]]))
                for ei, end in enumerate((95, 120)):
                    a, b = [info.assign.raw.measures(t[:, :end]) for t in (trace, c[6])]
                    diff = a-b
                    avg = diff.mean(0)
                    avg[0] *= 100/b[:, 0].mean()
                    np.testing.assert_allclose(avg, effects[rows, choice, 2*i+ei].sum(0), rtol=0, atol=1e-8)
                    assert (avg <= info.LIMIT+1e-8).all()
                    for j, d in enumerate(np.unique(day)):
                        bad[j] |= (diff[day == d, 1:].mean(0) > info.LIMIT[1:]+1e-9).any()
            np.testing.assert_array_equal(bad, marked)
        assert flags[mode, "paired"] >= max(flags[mode, "raw"], flags[mode, "refit"])
    for label in ("paired", "raw", "refit"):
        scores = [flags[m, label] for m in MODES]
        assert scores == sorted(scores, reverse=True)
    print(seed, stage, [flags[m,"paired"] for m in MODES], flush=True)
    return results, witness


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    bounds, witnesses = [], []
    for seed in ([12] if args.pilot else range(10, 15)):
        for stage in (("check",) if args.pilot else ("fit", "check")):
            a, b = run(args.root, seed, stage)
            bounds.extend(a)
            witnesses.extend(b)
    if not args.pilot:
        pd.DataFrame(bounds).to_csv(HERE/"bounds.csv", index=False)
        pd.DataFrame(witnesses).to_csv(HERE/"witness.csv", index=False)
