"""Limit only scheduled downward amendments to the unmodified FCSRL command."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e327"))
from consecutive import HistoricalStudy, Selector, STEPS, WORLDS, factor, load_plans, publish, recovery_brake, save_complete
from grid_data import park
from overnight import coast, compare

PROJECT = "e332_bounded_cuts"
BINS = [2., 3., 3.5, 4., 5.]
ARMS = ("conditional", "pooled", "suppress")
KEYS = ("air", "nh4", "max_do")
COUNTS = ("requested", "unchanged", "partial", "cancelled", "postpark_changed")


def floors(study, stage, dates):
    source = pd.read_pickle(study.prep / "data.pkl")
    train = np.array(source["days"]["train"][:84])
    rows = []
    levels = []
    pooled = []
    for i, day in enumerate(dates):
        days = np.delete(train, np.arange(i*7, i*7+7)) if stage == "fit" else train
        if stage == "fit":
            assert day == train[i*7]
        assert day not in days
        data = pd.concat([source["data"].loc[d, ["nh4", "air"]] for d in days])
        assert len(data) == 96*len(days) and np.isfinite(data).all().all()
        groups = np.searchsorted(BINS, data.nh4)
        lower = []
        total = np.quantile(data.air, .05)
        for band in range(6):
            sample = data.air.to_numpy()[groups == band]
            assert len(sample)
            value = np.quantile(sample, .05)
            lower.append(value)
            rows.append(dict(day=day, band=band, size=len(sample), floor=value, pooled=total,
                             training_days="|".join(days)))
        levels.append(lower)
        pooled.append(total)
    return np.repeat(levels, 5, axis=0), np.repeat(pooled, 5), pd.DataFrame(rows)


def limit(actor, proposed, scale, lower):
    old = park.choices.old
    base, raw = old.action_to_air(actor), old.action_to_air(proposed)
    cut = (scale < 1000) & (raw < base)
    adjusted = proposed.copy()
    cancel = cut & (lower >= base)
    partial = cut & (lower > raw) & (lower < base)
    adjusted[cancel] = actor[cancel]
    adjusted[partial] = old.air_to_action(lower[partial])
    assert np.all(adjusted[cut] >= proposed[cut]) and np.all(adjusted[cut] <= actor[cut])
    return adjusted, cut


@torch.no_grad()
def simulate(study, dates, world, plans, arm, levels, pooled):
    env = study.envs[world]
    env.reset(park.choices.old.all_episodes(dates, 5))
    selector = Selector(plans)
    guard = recovery_brake(study.forecast)
    shadow = recovery_brake(study.forecast)
    codes = np.zeros(len(env.member), int)
    counts = np.zeros((len(codes), len(COUNTS)), int)
    values = []
    for step in range(95):
        obs = env.obs()
        if step in STEPS:
            sensors = obs[:, [5, 9]]
            np.testing.assert_array_equal(sensors, np.repeat(sensors[::5], 5, axis=0))
            order = np.repeat(selector(step//6, sensors[::5]), 5)
            assert not codes[order > 0].any()
            codes[order > 0] = order[order > 0]
        scale = factor(codes, step)
        actor = study.agent.act_det(obs)[:, 0]
        proposed = actor.copy()
        for multiplier in np.unique(scale[scale != 1000]):
            mask = scale == multiplier
            proposed[mask] = park.choices.old.scale(actor[mask], int(multiplier))
        if arm == "conditional":
            lower = levels[np.arange(len(codes)), np.searchsorted(BINS, env.state[:, 0].astype(np.float32))]
        elif arm == "pooled":
            lower = pooled
        elif arm == "suppress":
            lower = np.full(len(codes), np.inf)
        else:
            raise ValueError(arm)
        adjusted, cut = limit(actor, proposed, scale, lower)
        command, _ = guard(obs, adjusted, env)
        changed = adjusted != proposed
        if changed.any():
            before, _ = shadow(obs, proposed, env)
            changed_after = park.choices.old.action_to_air(command) != park.choices.old.action_to_air(before)
            assert not changed_after[~changed].any()
        else:
            changed_after = changed
        cancelled = changed & (adjusted == actor)
        counts += np.column_stack((cut, cut & ~changed, changed & ~cancelled, cancelled, changed_after))
        _, _, _, _, info = env.step(command)
        values.append(np.column_stack((info["air"], env.state[:, 0], env.state[:, 2:].max(axis=1))))
    path = np.concatenate((np.stack(values, axis=1), coast(study, env, guard)), axis=1)
    assert path.shape == (len(codes), 120, 3) and np.isfinite(path).all()
    np.testing.assert_array_equal(counts[:, 0], counts[:, 1:4].sum(axis=1))
    return dict(day=np.repeat(dates, 5), member=env.member.copy(), code=codes, counts=counts,
                **{key: path[:, :, i] for i, key in enumerate(KEYS)})


def run(root, seed):
    study = HistoricalStudy(seed, root / PROJECT)
    for stage in ("fit", "check"):
        dates = study.dates[stage]
        plans = load_plans(root, seed, stage, dates)
        levels, pooled, calibration = floors(study, stage, dates)
        dest = study.out / stage
        dest.mkdir(exist_ok=True)
        save_complete(calibration, dest / "floors.csv")
        scores = []
        for world in WORLDS:
            cell = dest / world
            cell.mkdir(exist_ok=True)
            refs = root / "e325_overnight" / f"s{seed}" / stage / world
            with np.load(refs / "interleaved.npz") as archive, np.load(refs / "neutral.npz") as neutral:
                reference, base = dict(archive), dict(neutral)
            for arm in ("original", *ARMS):
                counts = {}
                if arm == "original":
                    trace = reference
                else:
                    path = cell / (arm + ".npz")
                    if not path.exists():
                        publish(path, **simulate(study, dates, world, plans, arm, levels, pooled))
                    with np.load(path) as saved:
                        trace = dict(saved)
                    for key in ("day", "member", "code"):
                        np.testing.assert_array_equal(trace[key], reference[key])
                    # Before the first amended command each episode shares the original path.
                    for i, code in enumerate(trace["code"]):
                        end = ((int(code)-1)//3)*6 if code else 120
                        if trace["counts"][i, 2:4].sum() == 0:
                            end = 120
                        for key in KEYS:
                            np.testing.assert_array_equal(trace[key][i, :end], reference[key][i, :end])
                    counts = dict(zip(COUNTS, trace["counts"].sum(axis=0), strict=True))
                for metrics in compare(trace, base):
                    scores.append(dict(seed=seed, stage=stage, world=world, arm=arm, **counts, **metrics))
                print(seed, stage, world, arm, counts, flush=True)
        save_complete(pd.DataFrame(scores), dest / "scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", required=True, type=int, choices=range(10, 15))
    args = p.parse_args()
    out = args.root / PROJECT / f"s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.root, args.seed)
