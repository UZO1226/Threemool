"""Retrain or verify the original e50 learned arm using the e172 runner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import torch

from train_frozen import base, e133, fast, load_development, out, prep


def same_tree(first, second):
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(same_tree(first[k], second[k]) for k in first)
    if isinstance(first, torch.Tensor):
        return torch.equal(first, second)
    return first == second


def retrain(seed):
    torch.set_num_threads(1)
    base.DeviceConfig().select_device(-1)
    dest = out / "fcsrl_replay" / f"seed_{seed}"
    args = argparse.Namespace(method="fcsrl", seed=seed, out=dest, prepared=prep, updates=66)
    base.e30.train(args, load_data=load_development, dynamics=fast.FastDynamics,
                   agent_factory=base.common.make_agent)


def verify(seed):
    original = e133.REF / "runs/fcsrl" / f"seed_{seed}"
    new = out / "fcsrl_replay" / f"seed_{seed}"
    old_log, new_log = (e133.read(p / "train_log.json") for p in (original, new))
    assert len(old_log) == len(new_log) == 66
    exact = [a == b for a, b in zip(old_log, new_log)]
    checks = {}
    files = {f.name for f in (original / "model_final").iterdir()}
    assert files == {f.name for f in (new / "model_final").iterdir()}
    for name in sorted(files):
        old_file, new_file = (p / "model_final" / name for p in (original, new))
        if old_file.suffix == ".pt":
            old, current = (torch.load(p, map_location="cpu", weights_only=True) for p in (old_file, new_file))
            checks[name] = same_tree(old, current)
        else:
            checks[name] = e133.read(old_file) == e133.read(new_file)
    return dict(seed=seed, all_66_updates_identical=all(exact),
                first_difference=next((i+1 for i, same in enumerate(exact) if not same), None),
                checkpoint_identical=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="start five new e50 learned-arm runs")
    args = parser.parse_args()
    if args.train:
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(retrain, range(5)))
    rows = [verify(seed) for seed in range(5)]
    dest = out / "fcsrl_replay" / "audit.json"
    base.save(dest, rows)
    print(json.dumps(rows, indent=2))
