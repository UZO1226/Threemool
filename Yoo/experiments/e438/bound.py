"""Find one paired flow allocation satisfying all prespecified midnight initializations."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e437"))
import sensitivity as replay
sys.path.insert(0, str(HERE.parent / "e396"))
import exceptions

PROJECT = "e438_robust_flow_allocation"
MASKS = np.array([mask for mask in range(16) if mask.bit_count() <= 2])
KINDS = replay.CORRECTIONS


def assemble(root, seed, stage, world, study, smoke):
    neutral, days, members, _ = replay.source(root, seed, stage, world, "neutral")
    episodes = list(zip(days, members))
    center = replay.state_at_midnight(study, world, episodes, neutral)
    observed = np.stack([study.days[replay.overnight.successor(d)]["state"][0] for d in days])
    shifts = {key: np.zeros_like(center.state) for key in KINDS}
    shifts["water"] = observed - center.state
    shifts["nh4"][:, 0] = shifts["water"][:, 0]
    refs = {}
    for key, shift in shifts.items():
        tail, _ = replay.morning(study, center, shift)
        refs[key] = np.concatenate((neutral[:, :96], tail), axis=1)
    np.testing.assert_array_equal(refs["carry"], neutral)
    with np.load(root / "e416_four_flow_choices" / f"s{seed}" / f"{stage}_{world}.npz") as saved:
        np.testing.assert_array_equal(days, saved["day"])
        np.testing.assert_array_equal(members, saved["member"])
        paths = saved["paths"][MASKS]
        inactive = saved["code"] == 0
    variants = {key: paths.copy() for key in KINDS}
    for i, trace in enumerate(paths):
        arm = replay.state_at_midnight(study, world, episodes, trace)
        for key, shift in shifts.items():
            tail, _ = replay.morning(study, arm, shift)
            if key == "carry":
                np.testing.assert_array_equal(tail, trace[:, 96:])
            variants[key][i, :, 96:] = tail
            np.testing.assert_array_equal(variants[key][i, inactive], refs[key][inactive])
        if smoke and i == 1:
            print(seed, stage, world, "two complete branches matched before and after midnight", flush=True)
            return
    suffix = {key: block[:, :, 96:] for key, block in variants.items() if key != "carry"}
    suffix.update({f"neutral_{key}": refs[key][:, 96:] for key in suffix.copy()})
    replay.overnight.publish(study.out / f"{stage}_{world}.npz", day=days, member=members, masks=MASKS, **suffix)
    return days, members, variants, refs


def existing(seed, stage, days, members):
    old = pd.read_csv(HERE.parent / "e417" / "witness.csv")
    selected = old.query("seed == @seed and stage == @stage and k == 2 and group == 'paired' and world == 'raw'")
    mapping = selected.set_index(["day", "member"])["mask"].to_dict()
    picks = np.searchsorted(MASKS, [mapping.get((d, m), 0) for d, m in zip(days, members)])
    assert len(selected) == np.count_nonzero(picks)
    return picks


@torch.no_grad()
def run(root, seed, smoke):
    study = replay.overnight.HistoricalStudy(seed, root / PROJECT)
    bounds, metrics, witnesses = [], [], []
    nominal_table = pd.read_csv(HERE.parent / "e417" / "bounds.csv")
    baseline_metrics = pd.read_csv(HERE.parent / "e417" / "metrics.csv")
    for stage in ("fit", "check"):
        cases = {}
        for world in replay.overnight.WORLDS:
            item = assemble(root, seed, stage, world, study, smoke)
            if smoke:
                return
            days, members, all_paths, refs = item
            for key in KINDS:
                cases[world, key] = (all_paths[key], refs[key])
        paired = existing(seed, stage, days, members)
        costs = {k: exceptions.capacity.contributions(*case) for k, case in cases.items()}
        def evaluate(picks, method):
            passed = True
            for (world, key), (paths, neutral) in cases.items():
                chosen = paths[picks, np.arange(len(days))]
                for i, end in enumerate((95, 120)):
                    values = replay.stats(chosen, neutral, end)
                    predicted = costs[world, key][np.arange(len(days)), picks, i].sum(axis=0)
                    np.testing.assert_allclose(predicted, [-values["saving_pct"], values["nh"], values["do"],
                                                         values["mean_nh4"]], atol=1e-8, rtol=0)
                    passed &= values["half"]
                    if method == "original" and key == "carry":
                        old = baseline_metrics.query("seed == @seed and stage == @stage and k == 2 and group == 'paired' and world == @world and end == @end").iloc[0]
                        for field in (*replay.FIELDS, "saving_pct"):
                            np.testing.assert_allclose(values[field], old[field], rtol=0, atol=1e-8)
                    metrics.append(dict(seed=seed, stage=stage, method=method, world=world, correction=key,
                                        end=end, **values))
            for d, m, mask in zip(days, members, MASKS[picks]):
                witnesses.append(dict(seed=seed, stage=stage, method=method, day=d, member=m, mask=mask))
            return bool(passed)
        original_pass = evaluate(paired, "original")
        nominal = np.concatenate([c for (_, k), c in costs.items() if k == "carry"], axis=2)
        original_bound = nominal_table.query("seed == @seed and stage == @stage and k == 2 and group == 'paired'").iloc[0]
        least = exceptions.minimum(nominal)
        assert original_bound.feasible and np.count_nonzero(least) == original_bound.changes == np.count_nonzero(paired)
        # The original witness certifies optimality immediately if all tighter constraints hold.
        solution = paired if original_pass else exceptions.minimum(np.concatenate(list(costs.values()), axis=2))
        count = None
        if solution is not None:
            assert evaluate(solution, "robust")
            count = int(np.count_nonzero(solution))
            assert count >= int(original_bound.changes)
        bounds.append(dict(seed=seed, stage=stage, original_changes=int(original_bound.changes),
                           original_pass=original_pass, robust_feasible=solution is not None, robust_changes=count))
        print(seed, stage, bounds[-1], flush=True)
    for name, table in (("bounds", bounds), ("metrics", metrics), ("witness", witnesses)):
        pd.DataFrame(table).to_csv(study.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        run(args.root, args.seed, args.smoke)
    else:
        for name in ("bounds", "metrics", "witness"):
            table = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)])
            table.to_csv(HERE / f"{name}.csv", index=False)
