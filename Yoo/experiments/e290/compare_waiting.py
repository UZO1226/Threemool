"""Pair the registered waiting rule and greedy rule on identical physical paths."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e283"))
from verify_physical import STAGES, WORLDS, physical


def path_outcomes(path, days):
    with np.load(path) as f:
        dates, members = f["day"], f["member"]
        use = np.isin(dates, days)
        keys = pd.MultiIndex.from_arrays([dates[use], members[use]], names=["day", "member"])
        expected = pd.MultiIndex.from_product([days, range(5)], names=keys.names)
        pd.testing.assert_index_equal(keys.sort_values(), expected)
        actions = f["profile"][use]
        assert actions.shape == (len(keys), 7) and np.isin(actions, range(4)).all()
        active = actions > 0
        assert (active.sum(axis=1) <= 1).all()
        slot = np.where(active.any(axis=1), active.argmax(axis=1), -1)
        flow, nh, do = f["air"][use], f["nh4"][use], f["max_do"][use]
        values = np.column_stack([.25*flow.sum(axis=1), 15*(nh>4).sum(axis=1),
                                  15*(do>2).sum(axis=1), nh.mean(axis=1)])
    return keys, slot, actions, values


def compare(root, seed, stage, world):
    folder = root / "e290_single_profile" / f"s{seed}" / stage / world
    paths = [folder / f"{m}.npz" for m in ("wait_value", "greedy")]
    with np.load(paths[0]) as f:
        dates = np.unique(f["day"])
    if stage in ("early", "late"):
        start = "2021-09-11" if stage == "early" else "2021-10-21"
        dates = dates[-20:]
        np.testing.assert_array_equal(dates, pd.date_range(start, periods=20).strftime("%Y-%m-%d"))
    else:
        assert len(dates) == 12
    x, wait, actions, w = path_outcomes(paths[0], dates)
    y, greedy, control, g = path_outcomes(paths[1], dates)
    pd.testing.assert_index_equal(x, y)
    masks = {"both_neutral": (wait < 0) & (greedy < 0),
             "same_active": (wait >= 0) & (wait == greedy),
             "later": (greedy >= 0) & (wait > greedy),
             "unused": (greedy >= 0) & (wait < 0)}
    np.testing.assert_array_equal(sum(mask.astype(int) for mask in masks.values()), np.ones(len(x)))
    same = masks["both_neutral"] | masks["same_active"]
    np.testing.assert_array_equal(actions[same], control[same])
    delta = w-g
    np.testing.assert_allclose(delta[same], 0., atol=1e-9, rtol=0.)
    keys = ("air_m3", "nh_minutes", "do_minutes", "mean_nh4")
    rows = []
    components = []
    for kind, mask in masks.items():
        effect = delta[mask].sum(axis=0) / len(x)
        components.append(effect)
        rows.append(dict(seed=seed, stage=stage, world=world, decision=kind, paths=int(mask.sum()),
                         total_paths=len(x), **dict(zip(keys, effect))))
    # Independent physical aggregation uses each raw 15-minute series before period-level subtraction.
    independent = physical(paths[0], stage)[1] - physical(paths[1], stage)[1]
    np.testing.assert_allclose(np.sum(components, axis=0), independent, atol=1e-9, rtol=0.)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    rows = [r for s in range(10,15) for stage in STAGES for w in WORLDS for r in compare(args.root,s,stage,w)]
    print(pd.DataFrame(rows).to_csv(index=False), end="")
