"""Replay e174 air sequences with the same episode total or the same 95 flows."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e172"))
from train_frozen import fast, load_development, prep, root

OUT = root / "e177/main"
MAX_FLOW = 9000.0
ARMS = ("full", "frozen")
WORLDS = {"v11": prep, "past148": root / "e139/main/prefix148/prepared"}


def common_total(native, target):
    """Euclidean projection with the shared flow bounds in each row."""
    low = np.full((len(native), 1), -MAX_FLOW)
    high = -low
    for _ in range(52):
        mid = (low + high) / 2
        below = np.clip(native + mid, 0, MAX_FLOW).sum(axis=1, keepdims=True) < target
        low, high = np.where(below, mid, low), np.where(below, high, mid)
    return np.clip(native + (high + low) / 2, 0, MAX_FLOW)


def common_distribution(native, target_sorted, reverse=False):
    """Order identical available flow values by each policy's within-day ranks."""
    n = native.shape[1]
    order = (n - 1 - np.argsort(native[:, ::-1], kind="stable", axis=1)
             if reverse else np.argsort(native, kind="stable", axis=1))
    out = np.empty_like(native)
    np.put_along_axis(out, order, target_sorted, axis=1)
    return out


def check_math():
    a = np.array([[0., 0., 4500., 9000.], [4500., 4500., 4500., 4500.]])
    b = np.array([[9000., 3000., 0., 5000.], [4000., 7000., 7000., 2000.]])
    dist = (np.sort(a) + np.sort(b)) / 2
    for x in (a, b):
        for reverse in (False, True):
            np.testing.assert_array_equal(np.sort(common_distribution(x, dist, reverse)), dist)
        np.testing.assert_allclose(common_total(x, dist.sum(1, keepdims=True)).sum(1), dist.sum(1), atol=1e-7, rtol=0)
    np.testing.assert_array_equal(common_distribution(a, dist)[0], dist[0])
    np.testing.assert_array_equal(common_distribution(a, dist, True)[0], dist[0, [1,0,2,3]])
    np.testing.assert_allclose(common_total(a, np.array([[0.],[36000.]])), [[0]*4,[9000]*4], atol=1e-7,rtol=0)


def replay(env, episodes, air):
    env.reset(episodes)
    assert air.shape == (len(episodes), env.T) and np.isfinite(air).all()
    assert (air >= 0).all() and (air <= MAX_FLOW).all()
    values = {k: np.empty_like(air) for k in ("air", "nh4", "do", "v_nh4", "v_do")}
    for t in range(env.T):
        _, _, _, done, info = env.step(2 * air[:, t] / MAX_FLOW - 1)
        values["air"][:, t] = info["air"]
        values["nh4"][:, t] = env.state[:, 0]
        values["do"][:, t] = env.state[:, 2:].max(axis=1)
        values["v_nh4"][:, t] = info["v_nh4"]
        values["v_do"][:, t] = info["v_do"]
    assert done
    np.testing.assert_allclose(air, values["air"], atol=2e-12, rtol=0)
    return values


def execute(check_only):
    check_math()
    split, days = load_development(None)
    dates = split["val"]
    assert dates[0] == "2021-10-01" and dates[-1] == "2021-11-09" and len(dates) == 40
    episodes = [(d,m) for d in dates for m in range(5)]
    for world, model_dir in WORLDS.items():
        env = fast.BatchEnv(days, fast.FastDynamics(model_dir / "surrogate.pkl"))
        for seed in range(1 if check_only else 8):
            source = {}
            for arm in ARMS:
                p = root / f"e174/main/{arm}/seed_{seed}/{world}_off.npz"
                with np.load(p) as raw:
                    np.testing.assert_array_equal(raw["day"], [d for d,_ in episodes])
                    np.testing.assert_array_equal(raw["member"], [m for _,m in episodes])
                    source[arm] = raw["air"]
                    observed = replay(env, episodes, source[arm])
                    for name in observed:
                        np.testing.assert_allclose(observed[name],raw[name],atol=2e-10,rtol=0)
            if check_only:
                continue
            dest = OUT / world / f"seed_{seed}"
            dest.mkdir(parents=True, exist_ok=True)
            distribution = (np.sort(source["full"]) + np.sort(source["frozen"])) / 2
            target = distribution.sum(axis=1, keepdims=True)
            schedules = {"flat": np.broadcast_to(target / env.T, distribution.shape)}
            for arm, native in source.items():
                schedules[f"total_{arm}"] = common_total(native, target)
                for method, reverse in (("rank", False), ("reverse", True)):
                    schedule = common_distribution(native, distribution, reverse)
                    np.testing.assert_array_equal(np.sort(schedule), distribution)
                    schedules[f"{method}_{arm}"] = schedule
            for name, schedule in schedules.items():
                np.testing.assert_allclose(schedule.sum(1)*.25, target[:,0]*.25, atol=1e-6,rtol=0)
                values = replay(env, episodes, schedule)
                temp = dest / f"{name}.partial.npz"
                np.savez_compressed(temp, **values, day=[d for d,_ in episodes],member=[m for _,m in episodes])
                temp.replace(dest / f"{name}.npz")
            print(world, seed, "7 matched schedules and 2 native replays", flush=True)
    if check_only:
        print("Tie and bound tests passed. Four native paths reproduced for both simulators.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check","run"))
    execute(parser.parse_args().mode == "check")
