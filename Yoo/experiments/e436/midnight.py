"""Measure neutral carry versus observed initialization on matched successor mornings."""
import argparse
from copy import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e325"))
import overnight
from grid_data import park

PROJECT = "e436_neutral_morning"
FIELDS = ("air", "nh_minutes", "do_minutes", "mean_nh4")


def measurements(traces):
    air, nh4, max_do = np.moveaxis(traces, -1, 0)
    return np.column_stack((.25 * air.sum(axis=1), 15 * (nh4 > 4).sum(axis=1),
                            15 * (max_do > 2).sum(axis=1), nh4.mean(axis=1)))


@torch.no_grad()
def run(root, seed, smoke):
    study = overnight.HistoricalStudy(seed, root / PROJECT)
    rows = []
    unit = np.full(60, 1000)
    for stage in overnight.STAGES:
        dates = study.dates[stage]
        episodes = park.choices.old.all_episodes(dates, 5)
        tomorrow = [(overnight.successor(day), member) for day, member in episodes]
        for world in overnight.WORLDS:
            original = copy(study.envs[world])
            original.reset(episodes)
            reset = copy(study.envs[world])
            reset.reset(tomorrow)
            guard = overnight.recovery_brake(study.forecast)
            first = [overnight.physical_step(study, original, guard, unit) for _ in range(95)]
            carry = overnight.continue_env(original, study.days)
            bridge = overnight.physical_step(study, carry, guard, unit)
            for field in ("frac", "exo"):
                np.testing.assert_array_equal(carry.x[field][:, 96:121], reset.x[field][:, :25])
            np.testing.assert_array_equal(carry.member, reset.member)
            start_gap = carry.state[:, 0] - reset.state[:, 0]
            assert carry.t == 96 and reset.t == 0
            continued = np.stack([overnight.physical_step(study, carry, guard, unit) for _ in range(24)], axis=1)
            restarted = np.stack([overnight.physical_step(study, reset, guard, unit) for _ in range(24)], axis=1)
            assert carry.t == 120 and reset.t == 24
            replay = np.concatenate((np.stack(first + [bridge], axis=1), continued), axis=1)
            archive = root / overnight.PROJECT / f"s{seed}" / stage / world / "neutral.npz"
            with np.load(archive) as saved:
                np.testing.assert_array_equal(saved["day"], [day for day, _ in episodes])
                np.testing.assert_array_equal(saved["next_day"], [day for day, _ in tomorrow])
                np.testing.assert_array_equal(saved["member"], reset.member)
                for j, key in enumerate(("air", "nh4", "max_do")):
                    np.testing.assert_array_equal(replay[:, :, j], saved[key])
            delta = measurements(continued) - measurements(restarted)
            np.testing.assert_allclose(delta[:, 3], (continued[:, :, 1] - restarted[:, :, 1]).mean(axis=1), atol=1e-12)
            overnight.publish(study.out / f"{stage}_{world}.npz", day=np.array(dates).repeat(5),
                              member=reset.member, carry=continued, reset=restarted, start_gap=start_gap)
            for i, (day, member) in enumerate(episodes):
                rows.append(dict(seed=seed, stage=stage, world=world, day=day, member=member,
                                 morning=tomorrow[i][0], start_gap=start_gap[i],
                                 abs_mean_nh4=abs(delta[i, 3]), **dict(zip(FIELDS, delta[i]))))
            if smoke:
                print(seed, stage, world, "verified 120 transitions and 24 matched morning transitions", flush=True)
                return
    pd.DataFrame(rows).to_csv(study.out / "pairs.csv", index=False)


def report(root):
    pairs = pd.concat([pd.read_csv(root / PROJECT / f"s{s}" / "pairs.csv") for s in range(10, 15)])
    assert len(pairs) == 1200 and not pairs.duplicated(["seed", "stage", "world", "day", "member"]).any()
    grouped = pairs.groupby(["seed", "stage", "world"])
    assert (grouped.size() == 60).all()
    cells = grouped[[*FIELDS, "abs_mean_nh4"]].mean()
    cells["within_reference"] = cells.abs_mean_nh4 <= .030
    cells.to_csv(HERE / "cells.csv")
    pairs.to_csv(HERE / "pairs.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        run(a.root, a.seed, a.smoke)
