"""Compute paired marginal and interaction effects in physical units."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e330"))
from verify_bound import physical

MEASURES = ("air", "nh", "do", "mean_nh4")
ARMS = ("neutral", "first", "second", "both")
PROJECT = "e344_pulse_halves"


def contrasts(y):
    neutral, first, second, both = y
    early_alone = first - neutral
    early_with_late = both - second
    late_alone = second - neutral
    late_with_early = both - first
    interaction = early_with_late - early_alone
    np.testing.assert_allclose(interaction, late_with_early - late_alone, atol=1e-9, rtol=0)
    return dict(first_alone=early_alone, first_with_second=early_with_late,
                second_alone=late_alone, second_with_first=late_with_early,
                interaction=interaction)


def analyze(root, seed, stage, world, rows, effects, episodes):
    cell = Path(f"s{seed}") / stage
    folder = root / "e325_overnight" / cell / world
    with np.load(folder / "neutral.npz") as n, np.load(folder / "interleaved.npz") as b, \
            np.load(root / "e330_midpoint_opportunity" / cell / (world + ".npz")) as f, \
            np.load(root / PROJECT / cell / (world + ".npz")) as s:
        days, members, codes = b["day"], b["member"], b["code"]
        for data in (n, f, s):
            np.testing.assert_array_equal(days, data["day"])
            np.testing.assert_array_equal(members, data["member"])
        for data in (f, s):
            np.testing.assert_array_equal(codes, data["code"])
        neutral, both = [np.stack([data[k] for k in ("air","nh4","max_do")], axis=-1) for data in (n,b)]
        first, second = f["release"], s["late"]
    for i, code in enumerate(codes):
        cutoff = 6 * ((code - 1) // 3) + 6 if code else 120
        np.testing.assert_array_equal(first[i,:cutoff], both[i,:cutoff])
        np.testing.assert_array_equal(second[i,:cutoff], neutral[i,:cutoff])
        if not code:
            np.testing.assert_array_equal(first[i], neutral[i])
    for horizon, end in (("day",95), ("total",120)):
        key = dict(seed=seed, stage=stage, world=world, horizon=horizon)
        y = np.stack([physical(path, end) for path in (neutral,first,second,both)])
        volume = y[0,:,0].mean()
        for arm, delta in zip(ARMS, (y-y[0]).mean(axis=1)):
            saving = -100 * delta[0] / volume
            safe = (delta[1:] <= [0.,0.,.05]).all()
            rows.append(dict(**key, arm=arm, **dict(zip(MEASURES,delta)), saving_pct=saving,
                             safe=safe, positive=safe and saving>0, half=safe and saving>=.5))
        for name, contrast in contrasts(y).items():
            value = contrast.mean(axis=0)
            effects.append(dict(**key, effect=name, **dict(zip(MEASURES,value))))
            for d, m, c, val in zip(days, members, codes, contrast):
                episodes.append(dict(**key, day=d, member=m, code=c, effect=name, **dict(zip(MEASURES,val))))


def report(root):
    assert contrasts(np.array([7,9,10,17]))["interaction"] == 5
    rows, effects, episodes = [], [], []
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                analyze(root, seed, stage, world, rows, effects, episodes)
    outcomes = pd.DataFrame(rows)
    ref = pd.read_csv(HERE.parent / "e330/cells.csv").query("arm in ['release','continue']").copy()
    ref["arm"] = ref.arm.map({"continue":"both","release":"first"})
    keys = ["seed","stage","world","arm","horizon"]
    paired = outcomes.merge(ref, on=keys, validate="one_to_one")
    assert len(paired) == 80
    for m in (*MEASURES, "saving_pct"):
        np.testing.assert_allclose(paired[m+"_x"], paired[m+"_y"], rtol=0, atol=1e-8)
    outcomes.to_csv(HERE / "metrics.csv", index=False)
    pd.DataFrame(effects).to_csv(HERE / "contrasts.csv", index=False)
    pd.DataFrame(episodes).to_csv(root / PROJECT / "episode_contrasts.csv", index=False)
    six = pd.read_csv(HERE.parent / "e330/six_conditions.csv")[["seed","world"]]
    six = six.merge(outcomes.query("stage=='fit' and horizon=='total'"), on=["seed","world"], validate="one_to_many")
    assert len(six) == 24
    six.to_csv(HERE / "six_conditions.csv",index=False)
    seeds = outcomes.groupby(["arm","seed","stage"])[["positive","half"]].all()
    seeds.to_csv(HERE / "by_seed.csv")
    print(outcomes.groupby(["arm","horizon"])[["positive","half"]].sum())
    print(seeds.groupby(["arm","seed"]).all().groupby("arm").sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
