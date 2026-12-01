"""Evaluate a measured-DO veto against its identical-scale parent and native actor."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("air_scale", HERE.parent / "e215/evaluate.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
SCALES = (925, 950, 975)


def daily_pair(cell, scale, dates):
    """Check the physical command and the identical prefix, then count actual vetoes."""
    data = {}
    with np.load(cell / f"gate_{scale}.npz") as gated, np.load(cell / f"rule_{scale}.npz") as parent:
        for label, z in (("gate", gated), ("rule", parent)):
            air = z["air"]
            before, sensor = z["before"], z["before_do"]
            nh, oxygen = z["nh4"], z["max_do"]
            np.testing.assert_array_equal(z["day"], np.repeat(dates, 5))
            np.testing.assert_array_equal(z["member"], np.tile(range(5), len(dates)))
            assert air.shape == (5*len(dates), 95)
            assert all(np.isfinite(x).all() for x in (air, before, sensor, nh, oxygen))
            np.testing.assert_array_equal(sensor[:, 1:], oxygen[:, :-1].astype(np.float32))
            np.testing.assert_array_equal(before[:, 1:], nh[:, :-1].astype(np.float32))
            scaled = z["proposal"] * (scale / 1000)
            high = before >= 4
            high_do = sensor >= 1.8
            original = np.clip(scaled + 1125*(high.astype(int) - (before <= 2)), 0, 9000)
            veto = high & high_do
            corrected = np.where(veto, scaled, original) if label == "gate" else original
            np.testing.assert_allclose(air, corrected, atol=1e-8, rtol=0)
            actual_veto = veto & (original - scaled > 1e-7)
            rows = pd.DataFrame(dict(day=z["day"], air=air.sum(1)/4, nh=(nh > 4).sum(1)*15,
                                     do=(oxygen > 2).sum(1)*15, high=high.sum(1),
                                     opportunities=actual_veto.sum(1),
                                     veto_m3=((original-corrected)/4).sum(1)))
            data[label] = rows.groupby("day").mean()
        # Until an executed command first differs, the two trajectories must agree.
        diff = np.abs(gated["air"]-parent["air"]) > 1e-7
        prefix = ~np.maximum.accumulate(diff, axis=1)
        through_first = np.c_[np.ones(len(diff), bool), prefix[:, :-1]]
        for k in ("proposal", "before", "before_do"):
            np.testing.assert_allclose(gated[k][through_first], parent[k][through_first], rtol=0, atol=1e-7)
        for k in ("nh4", "max_do"):
            np.testing.assert_allclose(gated[k][prefix], parent[k][prefix], rtol=0, atol=1e-8)
    return data


def run(root, split):
    out = root / "e216"
    lock = out / "selection.json"
    if split == "train":
        scales = SCALES
        dates = pd.read_csv(HERE.parent / "e214/dates.csv")
    else:
        chosen = json.loads(lock.read_text())["selected"]
        if chosen not in SCALES:
            raise ValueError("No eligible training scale")
        scales = [chosen]
        dates = pd.read_csv(HERE.parent / "e211/dates.csv").query("prefix == 108")
    keep = dates.loc[dates.replay_free, "day"]
    assert len(keep) == (85 if split == "train" else 34)
    tables, rows = [], []
    for model, seed in product(("raw", "refit"), range(10, 15)):
        cell = out / split / model / f"s{seed}"
        native = (root / f"e214/{model}/s{seed}/actor.npz" if split == "train" else
                  root / f"e199/{model}/p108_s{seed}/actor_1000.npz")
        base = prior.daily(native, dates.day)
        tables.append(base.reset_index().assign(model=model, seed=seed, arm="actor", scale=1000))
        for scale in scales:
            pair = daily_pair(cell, scale, dates.day)
            for name, data in pair.items():
                tables.append(data.reset_index().assign(model=model, seed=seed, arm=name, scale=scale))
            for subset, index in (("replay", keep), ("all", dates.day)):
                m = {k: d.loc[index].mean() for k, d in pair.items()}
                m["actor"] = base.loc[index].mean()
                for arm, ref in (("gate", "actor"), ("rule", "actor"), ("gate", "rule")):
                    effect = prior.compare(m[arm][prior.METRICS], m[ref][prior.METRICS])
                    rows.append(dict(model=model, seed=seed, scale=scale, arm=arm, base=ref,
                                     subset=subset, high=m[arm].high, opportunities=m[arm].opportunities,
                                     veto_m3=m[arm].veto_m3, **effect))
    table = pd.DataFrame(rows)
    pd.concat(tables, ignore_index=True).to_csv(out / f"{split}_daily.csv", index=False)
    table.to_csv(out / f"{split}_comparisons.csv", index=False)
    if split == "train":
        primary = table.query("subset=='replay' and arm=='gate' and base=='actor'")
        summary, eligible = {}, []
        for scale, g in primary.groupby("scale"):
            assert len(g) == 10
            mean = float(g.arm_air.mean())
            summary[int(scale)] = dict(water_cells=int(g.water_ok.sum()), mean_air=mean,
                                       joint_seeds=int(g.groupby("seed").joint.all().sum()))
            if g.water_ok.all():
                eligible.append((mean, -int(scale)))
        content = json.dumps(dict(selected=-min(eligible)[1] if eligible else None,
                                  candidates=summary), indent=2) + "\n"
        if lock.exists():
            assert lock.read_text() == content
        else:
            tmp = lock.with_suffix(".part")
            tmp.write_text(content)
            tmp.replace(lock)
        print(content)
    else:
        print(table.groupby(["subset", "arm", "base", "seed"]).joint.all()
              .groupby(["subset", "arm", "base"]).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("train", "val"))
    args = p.parse_args()
    run(args.root, args.split)
