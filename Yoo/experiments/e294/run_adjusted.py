"""Choose a single schedule by adding a paired model change to archived physical effects."""
import argparse
import fcntl
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e293"))
from run_scenarios import PROJECT as PARENT, METHODS as CONTROLS, STAGES, WORLDS
from prescribe import HistoricalStudy, objective, physical_run, publish

PROJECT = "e294_paired_change"
METHOD = "paired_change"


def choose_adjusted(inputs):
    def change(field, shape):
        archived, current, historical = [np.asarray(inputs[m + field], dtype=float)
                                         for m in ("archived_cost", "current_start", "donor_start")]
        for value in (archived, current, historical):
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid forecast for {field}")
        return archived + (current - historical)

    costs = change("_cost", (2, 22, 4))
    volume = change("_volume", (2,))
    np.testing.assert_array_equal(costs[:, 0], np.zeros((2, 4)))
    code = objective(costs[:, None], volume[:, None])[0] if np.all(volume > 0) else 0
    return dict(code=code, cost=costs, volume=volume)


def await_path(path, wait):
    if wait:
        while not path.is_file():
            time.sleep(10)
    if not path.is_file():
        raise FileNotFoundError(path)


def make_plan(source, folder, stage, dates, wait):
    plans, openings, neighbors = [], [], []
    folder.mkdir(parents=True, exist_ok=True)
    for day in dates:
        entry = source / "forecasts" / stage / f"{day}_choice.npz"
        await_path(entry, wait)
        with np.load(entry) as f:
            np.testing.assert_array_equal(f["day"], day)
            assert day not in f["neighbors"] and (stage == "fit" or (f["neighbors"] < day).all())
            selected = choose_adjusted(f)
            openings.append(f["opening"])
            neighbors.append(f["neighbors"])
            record = dict(**selected, day=day, opening=openings[-1], neighbors=neighbors[-1],
                          controls=np.array([f[m].item() for m in CONTROLS]))
        path = folder / f"{day}.npz"
        if path.is_file():
            with np.load(path) as previous:
                for k in record:
                    np.testing.assert_array_equal(previous[k], record[k])
        else:
            publish(path, **record)
            print(stage, day, "adjusted", record["code"], "controls", record["controls"], flush=True)
        plans.append(selected["code"])
    return np.array(plans), np.stack(openings)


def run(root, seed, stages, wait):
    study = HistoricalStudy(seed, root / PROJECT)
    source = root / PARENT / f"s{seed}"
    with (study.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stage in stages:
            dates = np.asarray(study.dates[stage])
            codes, opening = make_plan(source, study.out / "plans" / stage, stage, dates, wait)
            assigned = np.repeat(codes, 5)
            for world in WORLDS:
                path = physical_run(study, stage, world, METHOD, None, assigned)
                with np.load(path) as trace:
                    np.testing.assert_array_equal(trace["code"], assigned)
                    np.testing.assert_array_equal(trace["day"], np.repeat(dates, 5))
                    np.testing.assert_array_equal(trace["member"], np.tile(np.arange(5), len(dates)))
                    np.testing.assert_array_equal(trace["initial"], np.repeat(opening, 5, axis=0))
            print(seed, stage, "adjusted policy operated in both worlds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    run(args.root, args.seed, args.stages, args.wait)
