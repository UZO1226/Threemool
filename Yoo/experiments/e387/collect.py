"""Replay archived action batches and integrate the measured daytime air in each phase."""
import argparse
from collections import defaultdict
from pathlib import Path
import fcntl
import sys

import numpy as np

HERE = Path(__file__).resolve().parent

PROJECT = "e387_day_phases"


def split_volume(path, codes):
    start = np.where(codes > 0, 6 * ((codes - 1) // 3) + 12, 120)
    time = np.arange(95)[None, :]
    masks = (time < start[:, None], (time >= start[:, None]) & (time < start[:, None] + 6),
             time >= start[:, None] + 6)
    air = path[:, :95, 0]
    parts = np.column_stack([np.where(mask, air, 0.).sum(1) * .25 for mask in masks])
    np.testing.assert_allclose(parts.sum(1), air.sum(1) * .25, atol=1e-8, rtol=0)
    return parts


def collect(root, seed):
    sys.path.insert(0, str(HERE.parent / "e380"))
    import archive

    study = archive.pi.HistoricalStudy(seed, root / PROJECT)
    source = root / archive.PROJECT / f"s{seed}"
    with (study.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for world in archive.pi.WORLDS:
            dest = study.out / world
            dest.mkdir(exist_ok=True)
            batches = defaultdict(list)
            schedule = {}
            for file in sorted((source / world).glob("*.npz")):
                with np.load(file) as data:
                    day = file.stem
                    np.testing.assert_array_equal(data["day"], [day] * 5)
                    code = data["code"]
                    np.testing.assert_array_equal(code, np.repeat(code[0], 5))
                    schedule[day] = int(code[0])
                    if not (dest / file.name).exists():
                        batches[tuple(data["batch"])].append(day)
            assert len(schedule) == 83
            for batch, pending in batches.items():
                days = np.repeat(batch, 5)
                codes = np.repeat([schedule.get(d, 0) for d in batch], 5)
                start = np.where(codes > 0, 6 * ((codes - 1) // 3) + 12, 120)
                following = {d: archive.successor(d) if d in schedule else d for d in batch}
                volumes, costs = [], []
                for action in archive.NAMES:
                    neutral = action == "off"
                    path, _ = archive.pi.simulate(
                        study, world, batch, np.zeros_like(codes) if neutral else codes,
                        "both" if neutral else action, initial_pulse=False, following=following,
                        recovery_switch=None if neutral else lambda t, *_: (t >= start) & (t < start + 6))
                    volumes.append(split_volume(path, codes))
                    costs.append(np.stack([archive.physical(path, end) for end in (95, 120)], axis=1))
                parts, costs = np.stack(volumes), np.stack(costs)
                np.testing.assert_array_equal(parts[..., 0], np.broadcast_to(parts[:1, :, 0], parts[..., 0].shape))
                for d in pending:
                    rows = days == d
                    with np.load(source / world / (d + ".npz")) as saved:
                        np.testing.assert_array_equal(saved["code"], codes[rows])
                        np.testing.assert_array_equal(saved["member"], np.arange(5))
                        np.testing.assert_array_equal(costs[:, rows], saved["cost"])
                        archive.pi.publish(dest / (d + ".npz"), day=days[rows], code=codes[rows],
                                           member=saved["member"], volume=parts[:, rows])
                print(seed, world, pending[0], len(pending), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    args = parser.parse_args()
    collect(args.root, args.seed)
