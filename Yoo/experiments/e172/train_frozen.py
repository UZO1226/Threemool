"""Paired e50 training with its randomly initialized representation held fixed."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e133"))
import trial as e133

base, fast, prep = e133.base, e133.fast, e133.PREP
root = prep.parents[1]
prefix = root / "e139/main/prefix148/prepared"
out = root / "e172/main"
modules = ("encoder", "fixed_encoder", "feasi_head", "proj_layer", "post_proj")


def load_development(_):
    manifest = e133.read(prefix / "manifest.json")
    assert base.sha(prefix / "data.pkl") == manifest["hashes"]["data.pkl"]
    splits, days = base.e30.load_days(prefix / "data.pkl")
    train = splits["train"] + splits["val"]
    assert train == sorted(days) and len(train) == 188
    assert len(splits["val"]) == 40 and train[-1] == "2021-11-09"
    # The e50 fallback fractions are unused if recorded airflow always exceeds 1.
    assert all(np.all(d["zone"].sum(axis=1) > 1) for d in days.values())
    return {"train": train, "val": splits["val"]}, days


def factory(method, seed, prepared, config):
    assert method == "frozen"
    agent = base.common.make_agent("fcsrl", seed, prepared, config)
    agent.repr_config = replace(agent.repr_config, frozen=True)
    return agent


def weights(agent, name):
    return {k: v.detach().clone() for k, v in getattr(agent, name).state_dict().items()}


def same(agent, name, original):
    return all(torch.equal(v, original[k]) for k, v in getattr(agent, name).state_dict().items())


def check():
    out.mkdir(parents=True, exist_ok=True)
    ref_hashes = e133.read(e133.REF / "manifest.json")["input_sha256"]
    for name in ("surrogate.pkl", "prior.pt", "normalizer.json"):
        assert base.sha(prep / name) == ref_hashes[name]
    splits, days = load_development(None)
    env = fast.BatchEnv(days, fast.FastDynamics(prep / "surrogate.pkl"))
    c = base.common.config(66)
    ref = e133.read(e133.REF / "runs/fcsrl/seed_0/train_log.json")[0]
    for frozen in (False, True):
        agent = factory("frozen", 0, prep, c) if frozen else base.common.make_agent("fcsrl", 0, prep, c)
        names = (*modules, "pi", "vr", "vc", "prior")
        if not frozen:
            initial = {k: weights(agent, k) for k in names}
        assert all(same(agent, k, initial[k]) for k in names)
        buf, diag = base.e30.collect(agent, c, env, splits["train"], np.random.default_rng(0))
        record = agent.update(buf)
        for k in diag:
            np.testing.assert_allclose(diag[k], ref[k], rtol=0, atol=1e-7)
        for k in ("std", "kl"):
            np.testing.assert_allclose(record[k], ref[k], rtol=0, atol=1e-6)
        for name in ("pi", "vr", "vc"):
            assert not same(agent, name, initial[name])
        assert all(same(agent, k, initial[k]) == frozen for k in modules)
    base.save(out / "check.json", {"initial_weights_equal": True, "first_e50_update_reproduced": True,
                                   "development_days": len(days), "first_collection": diag})


def train(seed):
    dest = out / "frozen" / f"seed_{seed}"
    args = argparse.Namespace(out=dest, prepared=prep, updates=66, seed=seed, method="frozen")
    base.e30.train(args, load_data=load_development, dynamics=fast.FastDynamics, agent_factory=factory)
    agent = factory("frozen", seed, prep, base.common.config(66))
    initial = {k: weights(agent, k) for k in (*modules, "pi", "vr", "vc")}
    agent.load(dest / "model_final")
    assert all(same(agent, k, initial[k]) for k in modules)
    assert all(not same(agent, k, initial[k]) for k in ("pi", "vr", "vc"))
    records = json.loads((dest / "train_log.json").read_text())
    assert len(records) == 66 and all("encoder" not in r for r in records)
    base.save(dest / "audit.json", {"frozen": True, "actor_and_critics_updated": True,
                                    "steps": 401280, "final_e30_val_label": "Oct1-Nov9 development"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--seed", type=int, choices=range(5))
    args = parser.parse_args()
    torch.set_num_threads(1)
    base.DeviceConfig().select_device(-1)
    if args.check:
        check()
    else:
        assert (out / "check.json").exists()
        train(args.seed)
