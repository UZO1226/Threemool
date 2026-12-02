"""Replay training schedules and truncate each incremental NH4 cost before the max recursion."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1109"))
from loss_paths import PRIOR, SOURCE, STEPS, T, configure, inputs, scores, targets
from data import evaluation, simulate

OUT = SOURCE.parent / "e1120"
PERIODS = ("held", "dev_raw")
ARMS = ("head", "feasibility")


def labels(cost):
    increments = cost.reshape(-1, 7).T
    end = np.zeros_like(increments)
    end[-1] = 1
    return T.base.feasibility_targets(increments, np.zeros_like(end), end, end, .9).T.ravel()


def prepare():
    OUT.mkdir(exist_ok=True)
    train, _, env, floor = T.base.world("raw")
    evaluation.reuse_identical_predictions(env)
    fb = joblib.load(SOURCE.parent / "e225/feedback.joblib")
    costs = {h: [] for h in (3, 6)}
    traces = []
    with np.load(SOURCE / "train.npz") as z:
        pairs = list(zip(z["day"], z["member"]))
        assert pairs == [(d, m) for d in train[:81] for m in range(4)]
        daily = z["value"]
        for i, script in enumerate(z["action"]):
            prefix = np.arange(7)[None, :] < np.arange(8)[:, None]
            plans = np.where(prefix[:, None, :], script[None, :, :], 1)
            state, trajectory = simulate(env, fb, floor, pairs, plans)
            traces.append(trajectory)
            np.testing.assert_array_equal(state, z["state"][i])
            np.testing.assert_array_equal(5 * trajectory.mean(-1).T, daily[i])
            delta = np.diff(trajectory, axis=0)
            np.testing.assert_allclose(5 * delta.mean(-1).T, np.diff(daily[i]), atol=1e-12, rtol=0)
            for h in costs:
                costs[h].append(np.stack([delta[j, :, 12*j:12*j+4*h].sum(-1) * (5/95)
                                          for j in range(7)], axis=-1))
    np.testing.assert_array_equal(labels(np.diff(daily)), targets(daily, "prefix"))
    agent = T.new("full", 0)
    output = {}
    for h, values in costs.items():
        cost = np.stack(values)
        target = labels(cost)
        for j in range(7):
            oracle = np.maximum(0, (cost[..., j:] * .9**np.arange(7-j)).max(-1))
            np.testing.assert_allclose(target.reshape(cost.shape)[..., j], oracle, atol=1e-12)
        transformed = np.log1p(target)
        outside = np.mean((transformed < agent.bucket_low) | (transformed > agent.bucket_high))
        print(h, "hours, outside fraction", outside, flush=True)
        output[f"cost{h}"] = cost
        output[f"y{h}"] = target.astype("float32")
        output[f"outside{h}"] = outside
    np.savez_compressed(OUT / "labels.npz", trace=np.array(traces), **output)


def archived(seed, arm, cond):
    path = PRIOR/f"seed{seed}/prefix_head.npz" if arm == "head" else SOURCE.parent/f"e1109/seed{seed}/feasibility.npz"
    with np.load(path) as old, np.load(SOURCE.parent/f"e1111/seed{seed}/{arm}.npz") as newer:
        pred = old[cond][-1] if arm == "head" else old[cond]
        np.testing.assert_array_equal(pred, newer[cond][0])
        return pred


def train_one(seed, hours, arm):
    dest = OUT / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / f"{arm}_{hours}.npz"
    if hours and final.is_file():
        return
    agent = T.new("full", seed)
    configure(agent, arm)
    with np.load(SOURCE/"train.npz") as z:
        actions = np.eye(4, dtype="float32")[z["action"].ravel()]
        buf = inputs(agent, z["state"], actions, z["value"])
    if hours:
        with np.load(OUT/"labels.npz") as z:
            buf["feasi"] = z[f"y{hours}"]
    batches = np.random.default_rng(110700 + seed).integers(len(actions), size=(STEPS,128))
    losses = []
    for idx in batches:
        info = agent.update_aux(buf, torch.from_numpy(idx))
        agent.finish_update()
        losses.append(info["encoder_pred_feasi"])
    predictions = {}
    for cond in PERIODS:
        with np.load(SOURCE/f"{cond}.npz") as z:
            predictions[cond] = scores(agent, z["state"])
        if not hours:
            np.testing.assert_array_equal(predictions[cond], archived(seed, arm, cond))
    assert all(np.isfinite(a).all() for a in [losses, *predictions.values()])
    if hours:
        partial = dest / f"{arm}_{hours}.part.npz"
        np.savez_compressed(partial, steps=STEPS, losses=losses, **predictions)
        partial.replace(final)
    print(seed, hours, arm, "complete", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("prepare","reproduce","fit"))
    parser.add_argument("seed", type=int, choices=range(32), nargs="?", default=0)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "reproduce":
        train_one(0, 0, "feasibility")
    else:
        for h in (3,6):
            for a in ARMS:
                train_one(args.seed, h, a)
