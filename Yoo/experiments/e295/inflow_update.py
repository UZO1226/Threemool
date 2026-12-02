"""Update morning scenario weights using three influent measurements at the second decision time."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e294"))
from run_adjusted import await_path
from run_scenarios import PROJECT as PARENT, HistoricalStudy, STAGES, WORLDS, evaluate, park, publish
from prescribe import STARTS, objective
from scenario_inputs import nearest_dates

PROJECT = "e295_three_hour_inflow"
METHODS = ("updated_inflow", "opening_inflow", "uniform_late")
CHANNELS = [5, 6, 9]
ALLOWED = np.r_[0, 4:22]


def donor_weights(actual, historical, scale):
    distance = np.sum(((actual[:, None] - historical) / scale[:, None])**2, axis=2)
    scores = -.5 * (distance - distance.min(axis=1, keepdims=True))
    weights = np.exp(scores)
    return weights / weights.sum(axis=1, keepdims=True)


def decide(effects, volume, weights):
    # Independent dates, two worlds, four inflow paths, five equally weighted members.
    multiplier = weights[:, None, :, None] * 4
    cost = (effects * multiplier[..., None, None]).mean(axis=(2, 3)).swapaxes(0, 1)
    base = (volume * multiplier).mean(axis=(2, 3)).T
    assert (base > 0).all() and np.isfinite(cost).all()
    return ALLOWED[objective(cost[:, :, ALLOWED], base)]


def archived_inflow(record, step):
    return np.asarray(record["exo"][step, [0, 1, 4]] / [1000., 10., 50.], dtype=np.float32)


def morning(root, seed, dates, stage, history, donors, wait):
    folder = root / PARENT / f"s{seed}" / "forecasts" / stage
    starts, references, scales, deltas, volumes = [], [], [], [], []
    for day in dates:
        costs, bases = [], []
        for world in WORLDS:
            path = folder / f"{day}_current_start_{world}.npz"
            await_path(path, wait)
            with np.load(path) as f:
                np.testing.assert_array_equal(f["day"], day)
                opening = f["opening"]
                chosen = nearest_dates(day, opening, history["day"], history["obs"], history["sd"])
                np.testing.assert_array_equal(f["neighbors"], chosen)
                assert day not in chosen and (stage == "fit" or (chosen < day).all())
                if costs:
                    np.testing.assert_array_equal(opening, first)
                first = opening
                costs.append(f["delta"])
                bases.append(f["volume"])
        eligible = history["obs"][history["day"] != day][:, CHANNELS]
        sd = eligible.std(axis=0)
        sd[np.ptp(eligible, axis=0) == 0] = 1
        assert np.all(sd > 0)
        scales.append(sd)
        starts.append(opening)
        references.append(np.stack([donors[d] for d in chosen], axis=1))
        deltas.append(costs)
        volumes.append(bases)
    return dict(opening=np.stack(starts), reference=np.stack(references).astype(float),
                scale=np.stack(scales), effects=np.array(deltas), volume=np.array(volumes))


class InflowSchedule:
    def __init__(self, method, data, members=5):
        self.method = method
        self.data = data
        self.members = members
        self.codes = None

    def __call__(self, obs, step):
        if step == 0:
            np.testing.assert_array_equal(obs, np.repeat(self.data["opening"], self.members, axis=0))
            self.initial = obs.copy()
            return np.zeros(len(obs), dtype=int)
        if step == 12:
            # The three exogenous sensors are identical across members of the same day.
            measured = obs[::self.members, CHANNELS].astype(float)
            np.testing.assert_array_equal(obs[:, CHANNELS], np.repeat(measured, self.members, axis=0))
            self.inflow = measured
            if self.method == "uniform_late":
                self.weights = np.full((len(measured), 4), .25)
            else:
                now = self.method == "updated_inflow"
                signal = measured if now else self.data["opening"][:, CHANNELS].astype(float)
                self.weights = donor_weights(signal, self.data["reference"][:, int(now)], self.data["scale"])
            chosen = decide(self.data["effects"], self.data["volume"], self.weights)
            self.codes = np.repeat(chosen, self.members)
        slot = STARTS.index(step)
        return np.where((self.codes > 0) & ((self.codes - 1) // 3 == slot), (self.codes - 1) % 3 + 1, 0)


def run(root, seed, stages, wait):
    study = HistoricalStudy(seed, root / PROJECT)
    with np.load(root / "e292_calendar_coverage" / f"s{seed}" / "model_all_84.npz") as model:
        history = {k: model[k] for k in ("day", "obs", "sd")}
    donors = {d: np.stack([archived_inflow(study.days[d], t) for t in (0, 12)]) for d in history["day"]}
    with (study.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stage in stages:
            days = study.dates[stage]
            plans = morning(root, seed, days, stage, history, donors, wait)
            episodes = park.choices.old.all_episodes(days, 5)
            for world in WORLDS:
                folder = study.out / stage / world
                folder.mkdir(parents=True, exist_ok=True)
                for method in METHODS:
                    path = folder / f"{method}.npz"
                    if not path.is_file():
                        selector = InflowSchedule(method, plans)
                        trace = evaluate(study, study.envs[world], episodes, method, None, select_profile=selector)
                        publish(path, **trace, initial=selector.initial, code=selector.codes,
                                inflow=selector.inflow, weights=selector.weights)
                print(seed, stage, world, "three observation policies operated", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10, 15))
    p.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    run(args.root, args.seed, args.stages, args.wait)
