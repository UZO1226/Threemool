"""Compare equal-prefix suffix menus with and without DO-improving alternatives."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e519"))
import bound

MODES = ("baseline", "improvements", "others", "all")
PROJECT = "e523_do_opportunity_bound"


def evaluate(root, seed):
    source = root / "e520_suffix_cost_contrasts" / f"s{seed}"
    pairs = pd.read_csv(source / "pairs.csv").query("method=='baseline'")
    decisions = pd.read_csv(source / "decisions.csv").query("method=='baseline'")
    metrics = pd.read_csv(source / "metrics.csv").query("method=='baseline'")
    records, witness = [], []
    for stage in ("fit", "check"):
        for world in bound.edit.WORLDS:
            case = bound.edit.info.read(root, seed, stage, world, masks=np.arange(16))
            day, member, code, _, cost, paths, neutral = case
            idx = np.arange(len(day))
            logs = decisions.query("stage==@stage and world==@world").set_index(["day", "member"])
            with np.load(source / f"{stage}_{world}_baseline.npz") as f:
                base = f["mask"]
                for key, expected in (("day", day), ("member", member), ("trace", paths[base, idx])):
                    np.testing.assert_array_equal(f[key], expected)
            allowed = np.zeros((len(day), 16), bool)
            allowed[idx, base] = True
            for r in idx[code > 0]:
                entry = logs.loc[day[r], member[r]]
                assert entry.chosen == base[r]
                if not entry.neighbors:
                    continue
                for m in range(16):
                    if m % 4 == base[r] % 4 and m.bit_count() <= 3 and (m ^ int(entry.parent)).bit_count() <= 2:
                        allowed[r, m] = True
                        stop = int(entry.step60)
                        np.testing.assert_array_equal(paths[m, r, :stop], paths[base[r], r, :stop])
            anchor = np.arange(16)[None] == base[:, None]
            improved = (cost[..., 2] < cost[idx, base, :, 2][:, None] - 1e-10).any(axis=2)
            alternatives = pairs.query("stage==@stage and world==@world")
            keys = ["day", "member", "mask"]
            labels = alternatives.groupby(keys)["do"].min() < 0
            active_rows, masks = np.where(allowed & ~anchor)
            index = pd.MultiIndex.from_arrays([day[active_rows], member[active_rows], masks], names=keys)
            assert labels.index.is_unique and len(index) == len(labels)
            np.testing.assert_array_equal(labels.loc[index], improved[active_rows, masks])
            menus = (anchor, allowed & (anchor | improved), allowed & ~improved, allowed)
            values = []
            for mode, menu in zip(MODES, menus):
                row, mask = np.where(menu)
                choice, value = bound.optimize(day, row, cost[row, mask], False)
                values.append(value)
                records.append(dict(seed=seed, stage=stage, world=world, mode=mode,
                                    options=len(row)-len(day), water=choice is not None,
                                    saving=value if choice is not None else np.nan, half=value >= .5-1e-8))
                if mode == "baseline":
                    old = metrics.query("stage==@stage and world==@world")
                    assert (choice is not None) == old.safe.all()
                    if choice is not None:
                        np.testing.assert_allclose(value, old.saving_pct.min(), atol=1e-8, rtol=0)
                if choice is None:
                    continue
                chosen = mask[choice]
                trace = paths[chosen, idx]
                savings = []
                for end in (95, 120):
                    calc = bound.edit.info.assign.raw.measures
                    ref = calc(neutral[:, :end])
                    delta = (calc(trace[:, :end])-ref).mean(0)
                    delta[0] *= 100 / ref[:, 0].mean()
                    savings.append(-delta[0])
                    assert (delta[1:] <= bound.LIMIT[1:]+1e-8).all()
                np.testing.assert_allclose(min(savings), value, atol=2e-7, rtol=0)
                for r in idx:
                    witness.append(dict(seed=seed, stage=stage, world=world, mode=mode, day=day[r],
                                        member=member[r], anchor=base[r], chosen=chosen[r]))
            assert values[0] <= min(values[1:3])+2e-7 and max(values[1:3]) <= values[3]+2e-7
    dest = root / PROJECT / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(dest / "bounds.csv", index=False)
    pd.DataFrame(witness).to_csv(dest / "witness.csv", index=False)
    print(seed, "both horizons and all four candidate menus verified", flush=True)


def collect(root):
    for filename in ("bounds", "witness"):
        df = pd.concat([pd.read_csv(root / PROJECT / f"s{s}" / f"{filename}.csv") for s in range(10, 15)])
        df.to_csv(HERE / f"{filename}.csv", index=False)
        if filename == "bounds":
            df.groupby(["seed", "mode", "stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    a = p.parse_args()
    bound.check_optimizer()
    if a.seed is None:
        collect(a.root)
    else:
        evaluate(a.root, a.seed)
