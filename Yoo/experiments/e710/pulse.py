"""Decompose a single actual low-risk reduction into immediate and later flow."""
import argparse
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e708_guard", HERE.parent / "e708/control.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

PROJECT = "e710_single_history_reduction"


def run(root, seed, smoke=False):
    study = guard.pi.HistoricalStudy(seed, root / PROJECT)
    bank, last_training = guard.alarms()
    dates = list(study.dates["early"])
    assert len(dates) == 40 and dates[0] > last_training
    if smoke:
        dates = dates[:1]
    chunks = []
    for world in ("raw", "refit"):
        direct = []
        episodes, (base, trial), (_, meter) = guard.simulate(study, world, dates, bank, first_only_log=direct)
        n = len(episodes)
        amounts = np.stack(direct, axis=1).reshape(2, n, 120)
        changed = meter[:, :, 1].astype(bool)
        used = changed.any(axis=1)
        assert (changed.sum(axis=1) <= 1).all() and not amounts[0].any()
        np.testing.assert_array_equal(amounts[1] > 0, changed)
        assert amounts.max() <= 112.5
        pulse = amounts[1].sum(axis=1)
        actual = (trial[:, :, 0] - base[:, :, 0]) / 4
        np.testing.assert_allclose(actual[changed], -amounts[1][changed], rtol=0, atol=1e-8)
        after = np.maximum.accumulate(changed, axis=1) & ~changed
        day, member = zip(*episodes)
        base_cost, trial_cost = guard.endpoints(base), guard.endpoints(trial)
        for j, end in enumerate((95, 120)):
            cost = trial_cost[:, j] - base_cost[:, j]
            later = (actual[:, :end] * after[:, :end]).sum(axis=1)
            np.testing.assert_allclose(cost[:, 0], later - pulse, rtol=0, atol=1e-8)
            np.testing.assert_array_equal(cost[~used], 0)
            chunks.append(pd.DataFrame(dict(seed=seed, world=world, half=np.where(np.isin(day, dates[:20]),"first","last"),
                          day=day, member=member, end=end, used=used, t=np.where(used, changed.argmax(1), -1),
                          baseline_air=base_cost[:, j, 0], direct=pulse, later=later, delta_air=cost[:, 0],
                          nh=cost[:, 1], do=cost[:, 2], mean_nh=cost[:, 3])))
        print(seed, world, int(used.sum()), flush=True)
    if not smoke:
        pd.concat(chunks, ignore_index=True).to_csv(study.out / "paired.csv", index=False)


def report(root):
    frame = pd.concat([pd.read_csv(root / PROJECT / f"s{s}/paired.csv") for s in range(10, 15)])
    keys = ["seed", "world", "half", "end"]
    assert (frame.groupby(keys).size() == 100).all()
    scores = frame.groupby(keys)[["baseline_air","direct","later","delta_air","nh","do","mean_nh"]].mean()
    scores["saving"] = -100 * scores.delta_air / scores.baseline_air
    scores["passed"] = (scores.saving >= .5-1e-9) & (scores.nh <= 1e-9) & (scores["do"] <= 1e-9) & (scores.mean_nh <= .05+1e-9)
    scores.to_csv(HERE / "metrics.csv")
    flags = scores.groupby("seed").passed.all()
    flags.to_csv(HERE / "by_seed.csv")
    used = frame[(frame.end == 120) & frame.used].copy()
    used["joint"] = (used.delta_air < -1e-8) & (used.nh <= 0) & (used["do"] <= 0)
    used["repaid"] = used.delta_air > 1e-8
    pairs = used.groupby(["half", "world"]).agg(paths=("used","size"), joint=("joint","sum"),
                repaid=("repaid","sum"), direct=("direct","mean"), later=("later","mean"), delta_air=("delta_air","mean"))
    pairs.to_csv(HERE / "acted.csv")
    print(pairs.round(2), "joint all criteria seeds", int(flags.sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, choices=range(10, 15))
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.seed is None:
        report(args.root)
    else:
        run(args.root, args.seed, args.smoke)
