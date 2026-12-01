"""Run the e174 full arm with only its two history input channels set to zero."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e174"))
import history as e174
import closed_loop as evaluator

OUT = e174.root / "e176/main"


class NullHistoryEnv(e174.HistoryEnv):
    def with_history(self, obs):
        return np.pad(obs, ((0, 0), (0, 2)))


def check():
    OUT.mkdir(parents=True, exist_ok=True)
    splits, days = e174.load_development(None)
    dyn = e174.fast.FastDynamics(e174.prep / "surrogate.pkl")
    real, zero = e174.HistoryEnv(days, dyn), NullHistoryEnv(days, dyn)
    episodes = [(d, i) for i, d in enumerate(splits["train"][:5])]
    rng = np.random.default_rng(176)
    o, q = real.reset(episodes), zero.reset(episodes)
    for _ in range(95):
        action = rng.uniform(-1, 1, len(episodes))
        o, *rest = real.step(action)
        q, *other = zero.step(action)
        np.testing.assert_array_equal(o[:, :11], q[:, :11])
        assert not q[:, -2:].any()
        np.testing.assert_array_equal(rest[1], other[1])
    config = e174.base.common.config(66)
    agent = e174.factory("full", 0, e174.prep, config)
    buf, diag = e174.collect(agent, config, real, splits["train"], np.random.default_rng(0))
    ref = json.loads((e174.OUT/"full/seed_0/train_log.json").read_text())[0]
    for k in diag:
        np.testing.assert_allclose(diag[k], ref[k], rtol=0, atol=1e-8)
    original = agent.finish_update
    captured = {}
    def check_move():
        probe = agent._sync_probe
        with torch.no_grad():
            before = agent.dist(probe).mean.double()
            result = original()
            after = agent.dist(probe).mean.double()
            direct = 4500 * (before-after).square().mean().sqrt().item()
            restored = 4500 * agent.log_std.exp().item() * np.sqrt(2*result["encoder_sync_kl"])
        np.testing.assert_allclose(direct, restored, atol=.15, rtol=.002)
        captured.update(direct=direct, from_kl=restored)
        return result
    with patch.object(agent, "finish_update", check_move):
        record = agent.update(buf)
    np.testing.assert_allclose(record["encoder_sync_kl"], ref["encoder_sync_kl"], atol=1e-10, rtol=0)
    other_agent = e174.factory("full", 0, e174.prep, config)
    other_buf, diag_zero = e174.collect(other_agent, config, zero, splits["train"], np.random.default_rng(0))
    np.testing.assert_array_equal(buf["obs"][:, :11], other_buf["obs"][:, :11])
    np.testing.assert_array_equal(buf["act"], other_buf["act"])
    assert not other_buf["obs"][:, -2:].any() and diag_zero == diag
    e174.base.save(OUT/"check.json", dict(e174_first_update_reproduced=True, null_only_last_two=True, **captured))


def setup():
    torch.set_num_threads(1)
    e174.base.DeviceConfig().select_device(-1)
    evaluator.setup("table")
    splits, days = e174.load_development(None)
    for world, orig in list(evaluator.G["env"].items()):
        evaluator.G["env"][world] = NullHistoryEnv(days, orig.dyn)


def trial(seed):
    with patch.object(e174, "OUT", OUT), patch.object(e174, "HistoryEnv", NullHistoryEnv):
        e174.train(("full", seed))
    with patch.object(evaluator, "OUT", OUT):
        evaluator.evaluate(("full", seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "run"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    e174.base.DeviceConfig().select_device(-1)
    if args.mode == "check":
        check()
    else:
        assert (OUT/"check.json").exists()
        with ProcessPoolExecutor(args.jobs, initializer=setup) as pool:
            list(pool.map(trial, range(8)))
