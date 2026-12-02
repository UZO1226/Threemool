"""Collect all eleven physically allowed continuation schedules on the frozen training dates."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e420"))
import contrast
sys.path.insert(0, str(HERE.parent / "e380"))
import archive

prior = contrast.prior
PROJECT = "e422_frozen_flow_branches"


def collect(root, seed, first_batch=False):
    study = prior.pi.HistoricalStudy(seed, root / PROJECT)
    _, codes_by_day = archive.frozen(root, seed, study)
    with (study.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for world in prior.pi.WORLDS:
            old_fit = prior.load(root, seed, "fit", world)
            groups = defaultdict(list)
            for date in sorted(codes_by_day):
                source = root / archive.PROJECT / f"s{seed}" / world / f"{date}.npz"
                with np.load(source) as f:
                    groups[tuple(f["batch"])].append(date)
                    assert (f["code"] == codes_by_day[date]).all()
            batches = sorted(groups, key=lambda g:(tuple(study.dates["fit"]) != g, g))
            assert tuple(study.dates["fit"]) == batches[0]
            dest = study.out / world
            dest.mkdir(exist_ok=True)
            for index, batch in enumerate(batches):
                target = dest / f"batch_{index}.npz"
                if target.exists():
                    if first_batch:
                        return
                    continue
                day = np.repeat(batch, 5)
                member = np.tile(np.arange(5), len(batch))
                keep = np.isin(day, groups[batch])
                codes = np.repeat([codes_by_day.get(d, 0) for d in batch], 5)
                following = {d:archive.successor(d) if d in codes_by_day else d for d in batch}
                neutral, _ = prior.pi.simulate(study, world, batch, np.zeros_like(codes), "both",
                                              initial_pulse=False, following=following)
                sensors = np.full((15, len(day), 11), np.nan)
                actions = np.full((15, len(day), 5), np.nan)
                sequences = []
                for mask in contrast.ALLOWED:
                    trace = prior.branches.simulate_mask(study, world, batch, codes, mask, actions, sensors, following)
                    sequences.append(trace)
                    if index == 0:
                        matched = (codes == 0) & (old_fit.code == 0)
                        matched |= (codes > 0) & (old_fit.code > 0) & ((codes - 1) // 3 == (old_fit.code - 1) // 3)
                        np.testing.assert_array_equal(trace[matched], old_fit.paths[mask, matched])
                paths = np.stack(sequences)
                if index == 0:
                    np.testing.assert_array_equal(day, old_fit.day)
                    np.testing.assert_array_equal(neutral, old_fit.neutral)
                for date in groups[batch]:
                    rows = day == date
                    source = root / "e409_frozen_costs" / f"s{seed}" / world / f"{date}.npz"
                    with np.load(source) as f:
                        np.testing.assert_array_equal(codes[rows], f["code"])
                        np.testing.assert_array_equal(member[rows], f["member"])
                        np.testing.assert_array_equal(contrast.physical(neutral[rows]), f["neutral"])
                        np.testing.assert_array_equal(contrast.physical(paths[0, rows]), f["cost"][0])
                active = np.flatnonzero(codes > 0)
                start = 12 + 6 * ((codes[active] - 1) // 3)
                for i, mask in enumerate(contrast.ALLOWED):
                    for slot in range(4):
                        width = 1 << slot
                        prefix = mask % width
                        node = width - 1 + prefix
                        t = start + 2 + slot
                        assert np.isfinite(sensors[node, active]).all()
                        np.testing.assert_array_equal(paths[i, active, t, 0], actions[node, active, int(bool(mask & width))])
                        earlier = np.searchsorted(contrast.ALLOWED, prefix)
                        before = np.arange(120)[None, :] < t[:, None]
                        np.testing.assert_array_equal(paths[i, active][before], paths[earlier, active][before])
                prior.pi.publish(target, day=day[keep], member=member[keep], code=codes[keep],
                                 masks=contrast.ALLOWED, paths=paths[:, keep], neutral=neutral[keep],
                                 actions=actions[:, keep], sensors=sensors[:, keep])
                print(seed, world, index, len(groups[batch]), "verified dates", flush=True)
                if first_batch:
                    return


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10, 15))
    p.add_argument("--first-batch", action="store_true")
    args = p.parse_args()
    collect(args.root, args.seed, args.first_batch)
