"""Run the four additional three-high commands on the same historical input batches as e422."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent

PROJECT = "e506_third_delivery_history"
EXTRA = np.array([m for m in range(16) if m.bit_count() == 3])


def generate(root, seed, pilot):
    sys.path.insert(0, str(HERE.parent / "e422"))
    import collect as old

    study = old.prior.pi.HistoricalStudy(seed, root / PROJECT)
    _, schedule = old.archive.frozen(root, seed, study)
    with (study.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for world in old.prior.pi.WORLDS:
            groups = defaultdict(list)
            for date in sorted(schedule):
                source = root / old.archive.PROJECT / f"s{seed}" / world / f"{date}.npz"
                with np.load(source) as f:
                    groups[tuple(f["batch"])].append(date)
                    assert (f["code"] == schedule[date]).all()
            batches = sorted(groups, key=lambda b: (tuple(study.dates["fit"]) != b, b))
            dest = study.out / world
            dest.mkdir(exist_ok=True)
            for i, batch in enumerate(batches):
                path = dest / f"batch_{i}.npz"
                if path.exists():
                    if pilot:
                        return
                    continue
                day = np.repeat(batch, 5)
                member = np.tile(np.arange(5), len(batch))
                rr = np.flatnonzero(np.isin(day, groups[batch]))
                code = np.repeat([schedule.get(d, 0) for d in batch], 5)
                following = {d: old.archive.successor(d) if d in schedule else d for d in batch}
                src = root / old.PROJECT / f"s{seed}" / world / path.name
                with np.load(src) as f:
                    for k, v in (("day", day[rr]), ("member", member[rr]), ("code", code[rr])):
                        np.testing.assert_array_equal(f[k], v)
                    ref = f["paths"]
                    actions = np.full((15, len(day), 5), np.nan)
                    sensors = np.full((15, len(day), 11), np.nan)
                    actions[:, rr], sensors[:, rr] = f["actions"], f["sensors"]
                    masks = f["masks"]
                new = []
                for mask in EXTRA:
                    trace = old.prior.branches.simulate_mask(study, world, batch, code, int(mask),
                                                             actions, sensors, following)[rr]
                    last = int(mask).bit_length()-1
                    before = mask ^ (1 << last)
                    index, = np.flatnonzero(masks == before)
                    step = np.where(code[rr] > 0, 14+6*((code[rr]-1)//3)+last, 120)
                    fixed = np.arange(120) < step[:, None]
                    np.testing.assert_array_equal(trace[fixed], ref[index][fixed])
                    active = np.flatnonzero(code[rr] > 0)
                    node = (1 << last)-1 + before
                    np.testing.assert_array_equal(trace[active, step[active], 0], actions[node, rr[active], 1])
                    assert np.isfinite(trace).all()
                    if i == 0:
                        with np.load(root / "e416_four_flow_choices" / f"s{seed}" / f"fit_{world}.npz") as source:
                            code0 = source["code"]
                            same = (code[rr] == 0) & (code0 == 0)
                            same |= (code[rr] > 0) & (code0 > 0) & ((code[rr]-1)//3 == (code0-1)//3)
                            assert same.any()
                            np.testing.assert_array_equal(trace[same], source["paths"][mask, same])
                    new.append(trace)
                old.prior.pi.publish(path, day=day[rr], member=member[rr], code=code[rr], masks=EXTRA, paths=np.stack(new))
                print(seed, world, i, "four extra schedules verified", flush=True)
                if pilot:
                    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    a = parser.parse_args()
    generate(a.root, a.seed, a.pilot)
