"""Summarize e50 native checkpoints using development dates and e169 controls."""
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from train_frozen import factory, out, prep, root

here = Path(__file__).resolve().parent
spec = spec_from_file_location("e169_eval", here.parent / "e169/evaluate.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
methods = ("fcsrl", "frozen", "ppo")
worlds = ("v11", "past148")


def generate():
    previous.setup()
    dates = previous.G["dates"]
    assert len(dates) == 40 and dates[-1] == "2021-11-09"
    for seed in range(5):
        saved = out / "frozen" / f"seed_{seed}"
        assert json.loads((saved / "audit.json").read_text())["steps"] == 401280
        agent = factory("frozen", seed, prep, previous.G["config"])
        agent.load(saved / "model_final")
        for world in worlds:
            env = previous.G["env"][world]
            _, logs = previous.old.rollout_log(env, dates, lambda obs: agent.act_det(obs)[:, 0])
            dest = out / f"frozen_{seed}_{world}_1000.npz"
            temp = dest.with_suffix(".partial.npz")
            np.savez_compressed(temp, **logs)
            temp.replace(dest)


def daily(method, seed, world):
    path = (out if method == "frozen" else root / "e169/main") / f"{method}_{seed}_{world}_1000.npz"
    with np.load(path) as log:
        assert log["air"].shape == (200, 95)
        np.testing.assert_array_equal(log["member"], np.tile(np.arange(5), 40))
        dates = pd.date_range("2021-10-01", periods=40).strftime("%Y-%m-%d")
        np.testing.assert_array_equal(log["day"], np.repeat(dates, 5))
        nh4 = (log["nh4"] > 4).sum(axis=1)
        do = (log["do"] > 2).sum(axis=1)
        np.testing.assert_array_equal(nh4, log["v_nh4"].sum(axis=1))
        np.testing.assert_array_equal(do, log["v_do"].sum(axis=1))
        data = {"air": log["air"].sum(axis=1) * .25, "cost": nh4 + do,
                "nh4_minutes": nh4 * 15, "do_minutes": do * 15}
        return pd.DataFrame(data, index=log["day"]).groupby(level=0).mean()


def report():
    rng = np.random.default_rng(0)
    blocks = ((rng.integers(40, size=(2000, 8, 1)) + np.arange(5)) % 40).reshape(2000, 40)
    means, pairs, days = [], [], []
    reference = pd.read_csv(here.parent / "e171/seed_differences.csv").query("panel=='e169'")
    for world in worlds:
        for seed in range(5):
            frames = {m: daily(m, seed, world) for m in methods}
            if world == "v11":
                recorded = json.loads((out / "frozen" / f"seed_{seed}" / "metrics.json").read_text())["val_final"]
                for name, key in (("air", "air_m3"), ("cost", "cost")):
                    np.testing.assert_allclose(frames["frozen"][name].mean(), recorded[key], atol=1e-8, rtol=1e-10)
            for method, frame in frames.items():
                means.append(dict(world=world, seed=seed, method=method, **frame.mean().to_dict()))
                days.append(frame.rename_axis("day").reset_index().assign(world=world, seed=seed, method=method))
            for a, b in combinations(methods, 2):
                diff = frames[a] - frames[b]
                air, cost = diff.air.to_numpy(), diff.cost.to_numpy()
                counts = np.rint(5 * cost).astype(int)
                np.testing.assert_allclose(counts, cost * 5, atol=1e-9, rtol=0)
                al, ah = np.quantile(air[blocks].mean(axis=1), [.025, .975])
                cl, ch = np.quantile(counts[blocks].mean(axis=1) / 5, [.025, .975])
                pair = dict(world=world, seed=seed, first=a, second=b, **diff.mean().to_dict(),
                            air_low=al, air_high=ah, cost_low=cl, cost_high=ch,
                            cost_better=int(ch < 0 and al <= 0), joint_better=int(ch < 0 and ah <= 0),
                            cost_worse=int(cl > 0 and ah >= 0), joint_worse=int(cl > 0 and al >= 0))
                if (a, b) == ("fcsrl", "ppo"):
                    old = reference.query("world==@world and seed==@seed").iloc[0]
                    for k in ("air", "cost", "air_low", "air_high", "cost_low", "cost_high"):
                        np.testing.assert_allclose(pair[k], old[k], rtol=1e-10, atol=1e-9)
                pairs.append(pair)
    pd.concat(days).to_csv(out / "daily.csv", index=False)
    pd.DataFrame(means).to_csv(out / "operating_points.csv", index=False)
    table = pd.DataFrame(pairs)
    table.to_csv(out / "paired.csv", index=False)
    summary = table.groupby(["world", "first", "second"]).agg(
        air=("air", "mean"), cost=("cost", "mean"), cost_better=("cost_better", "sum"),
        joint_better=("joint_better", "sum"), cost_worse=("cost_worse", "sum"), joint_worse=("joint_worse", "sum"))
    print(summary.round(3))
    summary.to_csv(out / "summary.csv")


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        generate()
    elif sys.argv[1:] != ["report"]:
        raise SystemExit("usage: native_report.py run|report")
    report()
