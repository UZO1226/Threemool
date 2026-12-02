"""Verify where the interaction in supplied volume occurs on the four pulse paths."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def partition(root, seed, stage, world):
    cell = Path(f"s{seed}") / stage
    old = root / "e325_overnight" / cell / world
    with np.load(old / "neutral.npz") as base, np.load(old / "interleaved.npz") as both, \
            np.load(root / "e330_midpoint_opportunity" / cell / (world + ".npz")) as first, \
            np.load(root / "e344_pulse_halves" / cell / (world + ".npz")) as second:
        day, member, codes = both["day"], both["member"], both["code"]
        for data in (base, first, second):
            np.testing.assert_array_equal(day, data["day"])
            np.testing.assert_array_equal(member, data["member"])
        neutral = base["air"]
        live = [first["release"][..., 0], second["late"][..., 0], both["air"]]
    with np.load(root / "e333_command_balance" / cell / world / "neutral.npz") as archived:
        np.testing.assert_array_equal(day, archived["day"])
        np.testing.assert_array_equal(member, archived["member"])
        proposal, _, neutral_command = archived["commands"].transpose(2, 0, 1)
        np.testing.assert_array_equal(neutral_command, neutral)
    fixed = []
    for arm in ("first", "second", "both"):
        with np.load(root / "e346_fixed_actor" / cell / world / (arm + ".npz")) as data:
            for name, value in (("day", day), ("member", member), ("code", codes)):
                np.testing.assert_array_equal(data[name], value)
            fixed.append(data["trace"][..., 0])
    stop = np.where(codes > 0, 6 * ((codes - 1) // 3) + 12, 120)
    prefix = np.arange(120) < stop[:, None]
    corrections = []
    corrected_neutral = np.abs(neutral - proposal) > 1e-6
    for arm, flow in zip(("first", "second", "both"), fixed):
        corrected_factual = np.abs(flow - proposal) > 1e-6
        category = 2 * corrected_neutral.astype(int) + corrected_factual
        delta = .25 * (flow - neutral)
        post_volume = np.where(prefix, 0, delta).sum(axis=1).mean()
        components = []
        for k, label in enumerate(("neither", "factual_only", "neutral_only", "both")):
            mask = (~prefix) & (category == k)
            value = np.where(mask, delta, 0).sum(axis=1).mean()
            components.append(value)
            corrections.append(dict(seed=seed, stage=stage, world=world, arm=arm,
                                    corrected=label, transitions=int(mask.sum()), air_m3=value,
                                    post_air_m3=post_volume))
        np.testing.assert_allclose(sum(components), post_volume, rtol=0, atol=1e-8)
    rows = []
    for name, end in (("day", 95), ("total", 120)):
        result = dict(seed=seed, stage=stage, world=world, horizon=name)
        for mode, (front, back, both) in (("live", live), ("fixed", fixed)):
            interaction = .25 * ((both - back) - (front - neutral))[:, :end]
            mask = prefix[:, :end]
            before = np.where(mask, interaction, 0).sum(axis=1)
            after = np.where(mask, 0, interaction).sum(axis=1)
            np.testing.assert_allclose(before + after, interaction.sum(axis=1), rtol=0, atol=1e-8)
            result[mode + "_before"] = before.mean()
            result[mode + "_after"] = after.mean()
        np.testing.assert_array_equal(result["live_before"], result["fixed_before"])
        rows.append(result)
    return rows, corrections


def run(root):
    values, corrections = [], []
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                phases, parts = partition(root, seed, stage, world)
                values.extend(phases)
                corrections.extend(parts)
    frame = pd.DataFrame(values)
    scores = pd.read_csv(HERE / "contrasts.csv").query("effect=='interaction'")
    check = frame.merge(scores, on=["seed","stage","world","horizon"], validate="one_to_one")
    assert len(check) == 40
    for mode in ("live","fixed"):
        np.testing.assert_allclose(check[mode+"_before"] + check[mode+"_after"],
                                   check["air_"+mode], rtol=0, atol=1e-8)
    frame.to_csv(HERE/"phase_air.csv", index=False)
    pd.DataFrame(corrections).to_csv(HERE/"correction_air.csv", index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
