"""Replay a common water-state offset in paired neutral and intervention mornings."""
import argparse
from copy import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e436"))
from midnight import overnight, park, measurements

PROJECT = "e437_paired_midnight"
CORRECTIONS = ("carry", "nh4", "water")
FIELDS = ("air", "nh", "do", "mean_nh4")


def source(root, seed, stage, world, name):
    folder = f"s{seed}"
    if name in ("neutral", "interleaved"):
        path = root / overnight.PROJECT / folder / stage / world / f"{name}.npz"
    elif name == "paired":
        path = root / "e433_matured_flow_planning" / folder / f"{stage}_{world}_paired.npz"
    else:
        path = root / "e422_expanded_cost_policy" / folder / f"frozen83_{world}.npz"
    with np.load(path) as data:
        trace = data["trace"] if "trace" in data else np.stack([data[k] for k in ("air", "nh4", "max_do")], axis=-1)
        return trace, data["day"], data["member"], data["code"]


def state_at_midnight(study, world, episodes, trace):
    env = copy(study.envs[world])
    env.reset(episodes)
    for t in range(96):
        if t == 95:
            env = overnight.continue_env(env, study.days)
        air = trace[:, t, 0]
        zone = air[:, None] * env.x["frac"][:, t]
        env.state = env.dyn.step(env.state, env.x["exo"][:, t], zone, env.prev_zone, env.member)
        env.prev_air, env.prev_zone = air, zone
        env.t += 1
        np.testing.assert_array_equal(env.state[:, 0], trace[:, t, 1])
        np.testing.assert_array_equal(env.state[:, 2:].max(axis=1), trace[:, t, 2])
    return env


def morning(study, original, offset):
    env = copy(original)
    shifted = original.state + offset
    env.state = np.clip(shifted, 0, env.dyn.hi)
    residual = env.state - shifted
    guard = overnight.recovery_brake(study.forecast)
    unit = np.full(len(env.member), 1000)
    tail = np.stack([overnight.physical_step(study, env, guard, unit) for _ in range(24)], axis=1)
    assert env.t == 120 and original.t == 96
    return tail, residual


def stats(trace, neutral, end):
    current = measurements(trace[:, :end]).mean(axis=0)
    base = measurements(neutral[:, :end]).mean(axis=0)
    d = current - base
    saving = -100 * d[0] / base[0]
    safe = bool((d[1:] <= [1e-9, 1e-9, .05 + 1e-9]).all())
    return dict(zip(FIELDS, d), saving_pct=saving, safe=safe, half=safe and saving >= .5 - 1e-9)


def original_result(root, seed, name, stage, world, end):
    if name == "interleaved":
        t = pd.read_csv(HERE.parent / "e325" / "physical.csv")
        horizon = "day" if end == 95 else "total"
        row = t.query("seed == @seed and method == @name and stage == @stage and world == @world and horizon == @horizon")
    elif name == "paired":
        t = pd.read_csv(root / "e433_matured_flow_planning" / f"s{seed}" / "metrics.csv")
        row = t.query("method == @name and stage == @stage and world == @world and end == @end")
    else:
        t = pd.read_csv(root / "e422_expanded_cost_policy" / f"s{seed}" / "metrics.csv")
        row = t.query("cohort == 'frozen83' and world == @world and end == @end")
    assert len(row) == 1
    return row.iloc[0]


@torch.no_grad()
def run(root, seed, smoke):
    study = overnight.HistoricalStudy(seed, root / PROJECT)
    records = []
    for stage in overnight.STAGES:
        dates = study.dates[stage]
        episodes = park.choices.old.all_episodes(dates, 5)
        for world in overnight.WORLDS:
            ref, day, member, _ = source(root, seed, stage, world, "neutral")
            np.testing.assert_array_equal(day, [d for d, _ in episodes])
            np.testing.assert_array_equal(member, [m for _, m in episodes])
            center = state_at_midnight(study, world, episodes, ref)
            observed = np.stack([study.days[overnight.successor(d)]["state"][0] for d in day])
            shifts = dict(carry=np.zeros_like(observed), water=observed - center.state)
            shifts["nh4"] = shifts["water"].copy()
            shifts["nh4"][:, 1:] = 0
            references = {k: morning(study, center, v) for k, v in shifts.items()}
            np.testing.assert_array_equal(references["carry"][0], ref[:, 96:])
            for name in (("interleaved", "paired", "frozen83") if stage == "check" else ("interleaved", "paired")):
                trace, dates2, members2, code = source(root, seed, stage, world, name)
                np.testing.assert_array_equal(dates2, day)
                np.testing.assert_array_equal(members2, member)
                arm = state_at_midnight(study, world, episodes, trace)
                tails = {}
                for key in CORRECTIONS:
                    tail, clipped = morning(study, arm, shifts[key])
                    baseline, base_clip = references[key]
                    if key == "carry":
                        np.testing.assert_array_equal(tail, trace[:, 96:])
                    np.testing.assert_allclose(np.clip(arm.state + shifts[key], 0, arm.dyn.hi)
                                               - np.clip(center.state + shifts[key], 0, center.dyn.hi),
                                               arm.state - center.state + clipped - base_clip, atol=1e-12, rtol=0)
                    total = np.concatenate((trace[:, :96], tail), axis=1)
                    neutral = np.concatenate((ref[:, :96], baseline), axis=1)
                    np.testing.assert_array_equal(total[code == 0], neutral[code == 0])
                    tails[key] = tail
                    for end in (95, 120):
                        values = stats(total, neutral, end)
                        if key == "carry" or end == 95:
                            expected = original_result(root, seed, name, stage, world, end)
                            for f in (*FIELDS, "saving_pct"):
                                np.testing.assert_allclose(values[f], expected[f], rtol=0, atol=1e-8)
                            assert values["half"] == expected.half
                        records.append(dict(seed=seed, stage=stage, world=world, method=name, correction=key,
                                            end=end, clipped_paths=(clipped != 0).any(axis=1).sum(),
                                            neutral_clipped_paths=(base_clip != 0).any(axis=1).sum(), **values))
                overnight.publish(study.out / f"{stage}_{world}_{name}.npz", day=day, member=member,
                                  **tails, **{f"neutral_{k}": v[0] for k, v in references.items()})
                if smoke:
                    print("verified original full path, recorded air replay and common shifts", flush=True)
                    return
        print(seed, stage, "checked", flush=True)
    pd.DataFrame(records).to_csv(study.out / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seed is None:
        table = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / "metrics.csv") for s in range(10, 15)])
        assert len(table) == 300
        table.to_csv(HERE / "metrics.csv", index=False)
        table.groupby(["seed", "method", "correction", "stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
    else:
        run(args.root, args.seed, args.smoke)
