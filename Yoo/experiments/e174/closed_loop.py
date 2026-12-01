"""Run native e174 policies with the same fixed Park actuator filter in both worlds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
import numpy as np
import torch

from history import ARMS, HERE, OUT, HistoryEnv, base, factory, fast, load_development, prep, root
from native_report import previous
from risk import FastRate, logits
from leaf_table import LeafTable

sys.path.insert(0, str(HERE.parent / "e157"))
from min_brake_park import MinAirBrake

WORLDS = ("v11", "past148")
FILTERS = ("off", "on")
G = {}


class NumericTrees:
    """e157/evaluate.py NumericTrees, using its checked finite-input inference."""
    def __init__(self, model):
        self.args = FastRate([model]).args
        self.n_features = model.n_features_in_

    def predict(self, x):
        assert x.shape[1] == self.n_features and np.isfinite(x).all()
        return logits(np.asarray(x, dtype=np.float64), *self.args)[:, 0]


def setup(backend="table"):
    assert (HERE.parent / "e157/min_brake_park.py").read_bytes() == (HERE.parents[2] / "Park/code/min_brake.py").read_bytes()
    torch.set_num_threads(1)
    base.DeviceConfig().select_device(-1)
    splits, days = load_development(None)
    paths = {"v11": prep / "surrogate.pkl", "past148": root / "e139/main/prefix148/prepared/surrogate.pkl"}
    G["env"] = {w: HistoryEnv(days, fast.FastDynamics(p)) for w, p in paths.items()}
    G["dates"] = splits["val"]
    assert len(G["dates"]) == 40 and G["dates"][-1] == "2021-11-09"
    dyn = fast.Dynamics(paths["v11"])
    for row in dyn.models:
        for i, orig in enumerate(row):
            wrapped = LeafTable(orig) if backend == "table" else NumericTrees(orig)
            x = np.random.default_rng(157).normal(size=(256, orig.n_features_in_))
            np.testing.assert_array_equal(orig.predict(x), wrapped.predict(x))
            row[i] = wrapped
    G["brake_dyn"] = dyn


def brake(dyn):
    return MinAirBrake(dyn, 3.5, 1, "others", **previous.old.run_e38.BRAKE)


def check():
    """Match the actual first four actions and interventions to unaccelerated Park code."""
    full_agent = factory("full", 0, prep, base.common.config(66))
    slow = brake(fast.Dynamics(prep / "surrogate.pkl"))
    quick = brake(G["brake_dyn"])
    env = G["env"]["past148"]
    obs = env.reset([(d, m) for d in G["dates"][:3] for m in range(5)])
    for _ in range(4):
        raw = full_agent.act_det(obs)[:, 0]
        a, used = quick(obs[:, :11], raw, env)
        b, expected = slow(obs[:, :11], raw, env)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(used, expected)
        obs, *_ = env.step(a)
    print("four matched brake steps on development paths", flush=True)


def evaluate(key):
    arm, seed = key
    dest = OUT / arm / f"seed_{seed}"
    assert (dest / "audit.json").exists()
    agent = factory(arm, seed, prep, base.common.config(66))
    agent.load(dest / "model_final")
    for world in WORLDS:
        for mode in FILTERS:
            path = dest / f"{world}_{mode}.npz"
            if path.exists():
                continue
            guard = brake(G["brake_dyn"])
            def filter_action(obs, action, env):
                return guard(obs[:, :11], action, env)
            metrics, logs = previous.old.rollout_log(G["env"][world], G["dates"], lambda x: agent.act_det(x)[:, 0],
                                                       shield=filter_action if mode=="on" else None)
            assert logs["air"].shape == (200, 95)
            if (world, mode) == ("v11", "off"):
                ref = json.loads((dest / "metrics.json").read_text())["val_final"]
                for k in ("air_m3", "cost"):
                    np.testing.assert_allclose(metrics[k], ref[k], atol=1e-8, rtol=1e-10)
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **logs)
            tmp.replace(path)
            print("evaluated", arm, seed, world, mode, flush=True)


def watch(jobs, backend, reserved=()):
    pending = [(a,s) for s in range(8) for a in ARMS if f"{a}/{s}" not in reserved]
    with ProcessPoolExecutor(jobs, initializer=setup, initargs=(backend,)) as pool:
        active = {}
        while pending or active:
            for key, task in list(active.items()):
                if task.done():
                    task.result()
                    del active[key]
            for key in pending.copy():
                arm, seed = key
                if len(active) >= jobs:
                    break
                if (OUT / arm / f"seed_{seed}/audit.json").exists():
                    active[key] = pool.submit(evaluate, key)
                    pending.remove(key)
            if pending or active:
                time.sleep(3)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "watch", "replay"])
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--backend", choices=["table","old"], default="table")
    p.add_argument("--reserved", nargs="*", default=[], help="arm/seed pairs already running in another worker")
    args = p.parse_args()
    if args.mode == "check":
        setup(args.backend)
        check()
    elif args.mode == "replay":
        setup(args.backend)
        # Compare against a completed full slow-backend path, without touching it.
        path = OUT / "ppo/seed_1/v11_on.npz"
        agent = factory("ppo",1,prep,base.common.config(66))
        agent.load(path.parent / "model_final")
        guard = brake(G["brake_dyn"])
        _, actual = previous.old.rollout_log(G["env"]["v11"], G["dates"], lambda o: agent.act_det(o)[:,0],
                                             shield=lambda o,a,e: guard(o[:,:11],a,e))
        with np.load(path) as original:
            for k,v in actual.items():
                np.testing.assert_array_equal(v, original[k])
        print("all 19,000 transitions equal to prior shield implementation", flush=True)
    else:
        watch(args.jobs, args.backend, args.reserved)
