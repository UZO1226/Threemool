"""Select on prefix108 and evaluate the locked rule chronologically."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("matched_air", HERE.parent / "e212/evaluate.py")
matched = module_from_spec(spec)
spec.loader.exec_module(matched)
METRICS = ["air", "nh", "do"]


def daily(path, dates):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["day"], np.repeat(dates, 5))
        np.testing.assert_array_equal(z["member"], np.tile(range(5), len(dates)))
        air, nh, do = (z[key] for key in ("air", "nh4", "max_do"))
        assert all(v.shape == (len(dates)*5, 95) and np.isfinite(v).all() for v in (air, nh, do))
        t = pd.DataFrame(dict(day=z["day"], air=air.sum(1)/4, nh=(nh > 4).sum(1)*15,
                              do=(do > 2).sum(1)*15))
    return t.groupby("day")[METRICS].mean()


def compare(arm, base):
    diff = arm - base
    nh_ok = diff.nh <= 1e-7
    do_ok = diff["do"] <= 1e-7
    less_air = diff.air < -1e-6
    result = dict(less_air=less_air, nh_ok=nh_ok, do_ok=do_ok, water_ok=nh_ok and do_ok,
                  joint=less_air and nh_ok and do_ok, pct=100*diff.air/base.air)
    for prefix, vals in (("arm", arm), ("base", base), ("delta", diff)):
        result.update({f"{prefix}_{k}": v for k, v in vals.items()})
    return result


def run(root, split):
    dest = root / "e215"
    selection = dest / "selection.json"
    if split == "train":
        dates = pd.read_csv(HERE.parent / "e214/dates.csv")
        candidates = [800, 900]
    else:
        chosen = json.loads(selection.read_text())["selected"]
        if chosen is None:
            raise ValueError("No eligible training multiplier")
        candidates = [chosen]
        dates = pd.read_csv(HERE.parent / "e211/dates.csv").query("prefix == 108")
    keep = dates.loc[dates.replay_free, "day"]
    assert len(keep) == (85 if split == "train" else 34)
    frames, rows, budgets = [], [], []
    for world, seed in product(("raw", "refit"), range(10, 15)):
        cell = dest / split / world / f"s{seed}"
        if split == "train":
            old = root / f"e214/{world}/s{seed}"
            paths = {"actor_1000": old / "actor.npz", "rule_1000": old / "two_sided.npz",
                     "actor_1100": cell / "actor_1100.npz"}
        else:
            old = root / f"e199/{world}/p108_s{seed}"
            paths = {"actor_1000": old / "actor_1000.npz"}
        for scale in candidates:
            paths[f"rule_{scale}"] = cell / f"rule_{scale}.npz"
            paths[f"actor_{scale}"] = (cell if split == "train" else old) / f"actor_{scale}.npz"
        data = {arm: daily(path, dates.day) for arm, path in paths.items()}
        for arm, frame in data.items():
            frames.append(frame.reset_index().assign(model=world, seed=seed, arm=arm))
        for subset, index in (("replay", keep), ("all", dates.day)):
            scores = {k: v.loc[index].mean() for k, v in data.items()}
            for scale in candidates:
                for arm, base in ((f"rule_{scale}", "actor_1000"), (f"actor_{scale}", "actor_1000"),
                                  (f"rule_{scale}", f"actor_{scale}")):
                    rows.append(dict(model=world, seed=seed, subset=subset, arm=arm, base=base,
                                     **compare(scores[arm], scores[base])))
            if split == "train" and subset == "replay":
                points = np.stack([scores[f"actor_{a}"] for a in (800, 900, 1000, 1100)])
                result = matched.compare(points, scores["rule_1000"])
                result["rule_leads"] = result.pop("guard_leads")
                budgets.append(dict(model=world, seed=seed, min_air=points[:, 0].min(),
                                    max_air=points[:, 0].max(), **result))
    table = pd.DataFrame(rows)
    pd.concat(frames).to_csv(dest / f"{split}_daily.csv", index=False)
    table.to_csv(dest / f"{split}_comparisons.csv", index=False)
    if split == "train":
        pd.DataFrame(budgets).to_csv(dest / "equal_air.csv", index=False)
        stats, eligible = {}, []
        for scale in candidates:
            sub = table.query("subset == 'replay' and arm == @name and base == 'actor_1000'",
                              local_dict={"name": f"rule_{scale}"})
            assert len(sub) == 10
            mean_air = float(sub.arm_air.mean())
            stats[scale] = dict(quality_cells=int(sub.water_ok.sum()), mean_air=mean_air,
                                joint_seeds=int(sub.groupby("seed").joint.all().sum()))
            if sub.water_ok.all():
                eligible.append((mean_air, -scale))
        result = dict(selected=-min(eligible)[1] if eligible else None, candidates=stats)
        content = json.dumps(result, indent=2) + "\n"
        if selection.exists():
            assert selection.read_text() == content
        else:
            temp = selection.with_suffix(".tmp")
            temp.write_text(content)
            temp.replace(selection)
        print(content)
    else:
        print(table.groupby(["subset", "arm", "base", "seed"]).joint.all()
              .groupby(["subset", "arm", "base"]).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("train", "val"))
    a = p.parse_args()
    run(a.root, a.split)
