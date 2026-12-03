"""Choose each 3h cut from paired forecasts in a disjoint set of process fits."""
import argparse
from copy import copy
import os
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1132"))
import replay as previous

REF = previous.REF
ROOT = previous.ROOT
OUT = Path(os.getenv("E1134_OUT", ROOT / "e1134"))
OLD = (0, 198, 1, 2, 3, 4, 5, 6)
QS = previous.prev.old.QUANTILES
advance = REF.T.p.advance


def save(name, **arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    part = OUT / (name + ".part.npz")
    np.savez_compressed(part, **arrays)
    part.replace(OUT / (name + ".npz"))


def scenario(env, indices):
    """Copy all mutable simulator inputs and the future exogenous schedule by row."""
    fork = copy(env)
    fork.x = {key: value[indices] for key, value in env.x.items()}
    fork.episodes = [env.episodes[i] for i in indices]
    for name in ("state", "member", "prev_air", "prev_zone"):
        setattr(fork, name, getattr(env, name)[indices])
    return fork


def forecast(env, indices, models, fb, floor):
    count = len(indices)
    start = env.t
    branch = scenario(env, np.tile(indices, 2))
    factor = np.repeat([.9, 1.], count)
    targets = []
    for model in models:
        fork = copy(branch)
        fork.dyn = model
        change = []
        for step in range(start, 95):
            _, values = advance(fork, fb, factor if step < start+12 else 1., floor)
            change.append(values[:count, 1] - values[count:, 1])
        change = np.stack(change)
        targets.append([change[:12].mean(axis=0), 5 * change.sum(axis=0)/95])
    assert env.t == start
    return np.mean(targets, axis=0)


def setup():
    _, _, env, floor = REF.T.base.world("raw")
    REF.evaluation.reuse_identical_predictions(env)
    return env, floor, joblib.load(ROOT / "e225/feedback.joblib")


def calibrate(fit):
    env, floor, fb = setup()
    predictor, digest = REF.load_dynamics(env, fit)
    with np.load(ROOT / "e1112/train.npz") as z:
        days, members = z["day"], z["member"]
        env.reset([(d, m) for d in days for m in members])
        assert len(days) == 81 and len(members) == 4
        tables = []
        for stage in range(1, 7):
            for _ in range(12):
                advance(env, fb, 1., floor)
            np.testing.assert_array_equal(env.obs(), z["state"][:, stage, :11])
            table = forecast(env, np.arange(len(env.member)), [predictor], fb, floor)
            if fit == 0:
                for i, target in enumerate(("local","daily")):
                    np.testing.assert_allclose(table[i], z[target][:, stage], atol=1e-10, rtol=0.)
            tables.append(table)
    save(f"train_{fit}", scores=np.stack(tables), day=days, member=members, digest=digest)
    print("calibration", fit, flush=True)


def thresholds():
    panels = []
    for fit in OLD:
        with np.load(OUT / f"train_{fit}.npz") as z:
            panels.append(z["scores"])
            if panels[:-1]:
                np.testing.assert_array_equal(days, z["day"])
                np.testing.assert_array_equal(members, z["member"])
            days, members = z["day"], z["member"]
    cuts = np.quantile(np.mean(panels, axis=0), np.array(QS)/100, axis=-1)
    assert cuts.shape == (5,6,2) and np.isfinite(cuts).all()
    save("cutoffs", cuts=cuts, day=days, member=members, quantile=QS)


def evaluate(fit):
    env, floor, fb = setup()
    models = [REF.load_dynamics(env, key)[0] for key in OLD]
    env.dyn, digest = previous.dynamics(env, fit)
    with np.load(ROOT / f"e1131/dev_{fit}.npz") as z, np.load(OUT / "cutoffs.npz") as c:
        days, cuts = z["day"], c["cuts"]
        assert len(days) == 27 and not set(days) & set(c["day"])
        episodes = [(d, m) for d in days for m in range(5)]
        n = len(episodes)
        rules = [("B",0,False)] + [("N",q,True) for q in QS]
        with np.load(REF.OUT/"calibration.npz") as ref, np.load(previous.prev.old.OUT/"cutoffs.npz") as nq:
            base, actions = previous.prev.old.replay_rules(env, floor, fb, env.reset(episodes*len(rules)),
                                                          rules, {}, dict(ref), dict(nq), {}, n)
        ids = np.flatnonzero(np.isin(z["arm"], ["N","B"]))
        np.testing.assert_array_equal(z["trace"][ids], base)
        np.testing.assert_array_equal(z["actions"][ids], actions)
    env.reset(episodes * 10)
    trace = np.empty((10,n,95,3))
    scores = np.empty((10,n,6))
    actions = np.zeros((10,n,6), bool)
    for step in range(95):
        stage, offset = divmod(step, 12)
        if 1 <= stage <= 6 and offset == 0:
            # Equal rows share the day, member and full current state, including prior air.
            key = np.column_stack((np.tile(np.arange(n),10),env.state,env.prev_air,env.prev_zone))
            _, indices, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
            both = forecast(env, indices, models, fb, floor)[:,inverse].reshape(2,10,n)
            for arm in range(10):
                horizon, qi = divmod(arm, 5)
                scores[arm,:,stage-1] = both[horizon,arm]
                actions[arm,:,stage-1] = both[horizon,arm] <= cuts[qi,stage-1,horizon]
        factor = np.where(actions[:,:,stage-1].ravel(), .9, 1.) if 12 <= step < 84 else 1.
        _, values = advance(env, fb, factor, floor)
        trace[:,:,step] = values.reshape(10,n,3)
    assert np.isfinite(trace).all() and np.isfinite(scores).all()
    save(f"eval_{fit}", day=days, digest=digest, quantile=QS, scores=scores, actions=actions,
         trace=trace, metrics=REF.metrics(trace))
    print("evaluation",fit,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train","cutoffs","eval"))
    p.add_argument("fit", type=int, nargs="?")
    args = p.parse_args()
    if args.mode == "train" and args.fit in OLD:
        calibrate(args.fit)
    elif args.mode == "cutoffs":
        thresholds()
    elif args.mode == "eval" and args.fit in previous.prev.SEEDS:
        evaluate(args.fit)
    else:
        p.error("fit not in the fixed group")
