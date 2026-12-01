"""Independently reconstruct every decision from the historical library and per-path forecasts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_adjusted import CONTROLS, METHOD, PARENT, PROJECT, STAGES, WORLDS, await_path, choose_adjusted
from profile_results import report, save_complete
from run_common import read_tables
from run_stopping import baseline, check_path, options
from verify_common import choose
from verify_physical import verify

SOURCES = {METHOD: PROJECT, **dict.fromkeys(CONTROLS, PARENT)}


def reconstruct(model, folder, day):
    costs, volumes = [], []
    with np.load(folder / f"{day}_choice.npz") as choice:
        opening, neighbors = choice["opening"], choice["neighbors"]
    ordered = sorted((i for i, d in enumerate(model["day"]) if d != day),
                     key=lambda i: (sum(((model["obs"][i] - opening) / model["sd"])**2), model["day"][i]))
    indices = ordered[:4]
    np.testing.assert_array_equal(model["day"][indices], neighbors)
    for j, world in enumerate(WORLDS):
        effects, air = [], []
        for mode in ("current_start", "donor_start"):
            with np.load(folder / f"{day}_{mode}_{world}.npz") as f:
                np.testing.assert_array_equal(f["opening"], opening)
                np.testing.assert_array_equal(f["neighbors"], neighbors)
                assert f["delta"].shape == (4, 5, 22, 4) and f["volume"].shape == (4, 5)
                effects.append(f["delta"].reshape(20, 22, 4).mean(axis=0))
                air.append(f["volume"].ravel().mean())
        # Archive entries already average the five members of their original date.
        costs.append(model["cost"][j, indices].mean(axis=0) + (effects[0] - effects[1]))
        volumes.append(model["volume"][j, indices].mean() + (air[0] - air[1]))
    cost, volume = np.stack(costs), np.array(volumes)
    code = choose(cost[:, None], volume[:, None], [0], False) if min(volume) > 0 else 0
    return dict(cost=cost, volume=volume, code=code, opening=opening, neighbors=neighbors)


def probe(root):
    rng = np.random.default_rng(311)
    raw = rng.uniform(-1, 1, (2, 22, 4))
    current = raw.copy()
    raw[:, 0] = current[:, 0] = 0
    fields = {}
    for mode in CONTROLS:
        fields[mode + "_cost"] = raw.copy()
        fields[mode + "_volume"] = np.array([90., 110.])
    fields["archived_cost_cost"] = raw * 2
    np.testing.assert_array_equal(choose_adjusted(fields)["cost"], raw * 2)
    current[:, 1:, 0] += .75
    fields.update(current_start_cost=current, archived_cost_cost=raw)
    np.testing.assert_allclose(choose_adjusted(fields)["cost"], current, atol=1e-14, rtol=0)
    fields["archived_cost_volume"] = np.array([0., 100.])
    assert choose_adjusted(fields)["code"] == 0
    for seed in range(10,15):
        source = root / PARENT / f"s{seed}" / "forecasts" / "fit"
        day = "2021-05-06"
        with np.load(root / "e292_calendar_coverage" / f"s{seed}" / "model_all_84.npz") as model:
            independent = reconstruct(model, source, day)
        with np.load(source / f"{day}_choice.npz") as choice:
            main = choose_adjusted(choice)
        for key in main:
            np.testing.assert_allclose(main[key], independent[key], atol=1e-9, rtol=0)
    print("Two additive identities, neutral fallback and five first-day plans verified", flush=True)


def score(root, seed, stages, wait):
    out = root / PROJECT / f"s{seed}"
    parent = root / PARENT / f"s{seed}"
    rows = []
    with np.load(root / "e292_calendar_coverage" / f"s{seed}" / "model_all_84.npz") as model:
        for stage in stages:
            await_path(parent / stage / WORLDS[-1] / f"{CONTROLS[-1]}.npz", wait)
            with np.load(parent / f"plan_{stage}.npz") as plan:
                dates = plan["day"]
                codes = []
                for i, day in enumerate(dates):
                    expected = reconstruct(model, parent / "forecasts" / stage, day)
                    with np.load(out / "plans" / stage / f"{day}.npz") as saved:
                        for key in ("neighbors", "opening", "code"):
                            np.testing.assert_array_equal(saved[key], expected[key])
                        np.testing.assert_array_equal(saved["controls"], [plan[c][i] for c in CONTROLS])
                        for key in ("cost", "volume"):
                            np.testing.assert_allclose(saved[key], expected[key], rtol=0, atol=1e-9)
                        codes.append(saved["code"].item())
                codes = np.asarray(codes)
                kept = slice(-20, None) if stage in ("early", "late") else slice(None)
                rows.append(dict(seed=seed, stage=stage, dates=len(codes[kept]),
                                 active=int(np.count_nonzero(codes[kept])),
                                 **{f"different_{c}": int(sum(codes[kept] != plan[c][kept])) for c in CONTROLS}))
            for world, data in zip(WORLDS, read_tables(root, seed, stage, False)):
                with np.load(out / stage / world / f"{METHOD}.npz") as trace:
                    actual = check_path(trace, data, baseline(root, seed, stage, world), options(data["delta"]))
                    index = np.searchsorted(dates, trace["day"])
                    np.testing.assert_array_equal(dates[index], trace["day"])
                    np.testing.assert_array_equal(actual, codes[index])
    if tuple(stages) == tuple(STAGES):
        save_complete(pd.DataFrame(rows), out / "schedule_comparison.csv")
    report(root, [seed], stages, WORLDS, PROJECT, SOURCES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        probe(args.root)
    else:
        seeds = [args.seed] if args.seed is not None else list(range(10,15))
        for seed in seeds:
            score(args.root, seed, args.stages, args.wait)
        if args.seed is None and tuple(args.stages) == tuple(STAGES):
            combined = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / "schedule_comparison.csv") for s in seeds])
            save_complete(combined, args.root / PROJECT / "schedule_comparison.csv")
            report(args.root, seeds, STAGES, WORLDS, PROJECT, SOURCES)
            verify(args.root, seeds, ("e294",))
