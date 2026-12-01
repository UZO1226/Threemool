"""Substitute the completed no-cut transition only in the reactive controller's water budget."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import sys

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "e283"))
from feedback import OBSERVER_SHA, STAGES, WORLDS, HistoricalStudy, WaterBudget, observer, park, publish, simulate, water_cost
from summary import check_decisions

METHODS = ("both", "ammonia")


class ReferenceBudget(WaterBudget):
    def __init__(self, mode, baseline):
        if mode not in (*METHODS, "estimated"):
            raise ValueError(mode)
        super().__init__(len(baseline["nh4"]), "cumulative")
        self.mode = mode
        self.baseline = baseline
        self.nh_history = []
        self.do_history = []

    def observe(self, measured, estimate):
        # This method runs after the current command and physical transition.
        nh = estimate[:, 0] if self.mode == "estimated" else self.baseline["nh4"][:, self.count].astype(np.float32)
        oxygen = self.baseline["max_do"][:, self.count].astype(np.float32) if self.mode == "both" else estimate[:, 2:].max(1)
        self.nh_history.append(nh.copy())
        self.do_history.append(oxygen.copy())
        reference_cost = np.column_stack([nh > 4., oxygen > 2., nh]).astype(float)
        self.observe_difference(water_cost(measured) - reference_cost)


def reference_file(results, seed, stage, world, episodes):
    path = results / "e281_flow_memory" / f"s{seed}" / stage / world / "baseline.npz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as source:
        np.testing.assert_array_equal(source["day"], [d for d, _ in episodes])
        np.testing.assert_array_equal(source["member"], [m for _, m in episodes])
        data = {k: source[k] for k in ("air", "nh4", "max_do")}
    for value in data.values():
        assert value.shape == (len(episodes), 95) and np.isfinite(value).all()
    return data, digest


def rollout(study, env, episodes, dynamics, mode, base, **options):
    budget = ReferenceBudget(mode, base)
    result = simulate(study, env, episodes, dynamics, "cumulative", budget=budget, **options)
    result["used_nh4"] = np.stack(budget.nh_history, axis=1)
    result["used_do"] = np.stack(budget.do_history, axis=1)
    check_decisions(dict(result, estimated_nh4=result["used_nh4"], estimated_do=result["used_do"]), "cumulative")
    return result


def probe(results, study, dynamics, seed):
    # The first row isolates mean NH4. The second isolates the DO threshold.
    measured = np.array([[4., 0., 2., 0., 0.], [4.25, 0., 3., 0., 0.]], dtype=np.float32)
    estimated = np.array([[3.8, 0., 2., 0., 0.], [4.25, 0., 2., 0., 0.]], dtype=np.float32)
    base = {"nh4": np.array([[4.], [4.25]]), "max_do": np.array([[2.], [2.5]])}
    for mode, expected in (("estimated", [False, False]), ("ammonia", [True, False]), ("both", [True, True])):
        budget = ReferenceBudget(mode, base)
        assert budget.allow().all()
        budget.observe(measured, estimated)
        np.testing.assert_array_equal(budget.allow(), expected)
    episodes = park.choices.old.all_episodes(study.dates["fit"], 5)
    for world in WORLDS:
        env = study.envs[world]
        base, _ = reference_file(results, seed, "fit", world, episodes)
        replay = rollout(study, env, episodes, dynamics, "estimated", base, limit=12)
        with np.load(results / "e283_water_feedback" / f"s{seed}/fit" / world / "cumulative.npz") as original:
            for k in ("air", "nh4", "max_do", "estimated_nh4", "estimated_do", "allowed", "reference_air"):
                np.testing.assert_array_equal(replay[k], original[k][:, :12])
        exact = rollout(study, env, episodes, dynamics, "both", base, scale=1000, limit=12)
        assert exact["allowed"].all()
        for k in ("air", "nh4", "max_do"):
            np.testing.assert_array_equal(exact[k], base[k][:, :12])
        print(world, "archived feedback and unit-scale physical baseline verified", flush=True)
    modified = dict(base, nh4=base["nh4"].copy(), max_do=base["max_do"].copy())
    for k in ("nh4", "max_do"):
        modified[k][:, 8:] = 20.
    for mode in METHODS:
        a = rollout(study, env, episodes, dynamics, mode, base, limit=12)
        b = rollout(study, env, episodes, dynamics, mode, modified, limit=12)
        np.testing.assert_array_equal(a["used_nh4"], base["nh4"][:, :12].astype(np.float32))
        expected = base["max_do"][:, :12].astype(np.float32) if mode == "both" else a["estimated_do"]
        np.testing.assert_array_equal(a["used_do"], expected)
        assert np.any(a["used_nh4"][:, 8] != b["used_nh4"][:, 8])
        for k in ("air", "nh4", "max_do", "allowed", "estimated_nh4", "estimated_do", "reference_air"):
            np.testing.assert_array_equal(a[k][:, :9], b[k][:, :9])
        print(mode, "reference columns and action timing verified", flush=True)


def run(results, seed, stages, checking):
    out = results / "e285_reference_input"
    study = HistoricalStudy(seed, out)
    dynamics = observer(results)
    if checking:
        probe(results, study, dynamics, seed)
        return
    with (study.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stage in stages:
            episodes = park.choices.old.all_episodes(study.dates[stage], 5)
            for world in WORLDS:
                folder = study.out / stage / world
                folder.mkdir(parents=True, exist_ok=True)
                base, digest = reference_file(results, seed, stage, world, episodes)
                for mode in METHODS:
                    path = folder / f"{mode}.npz"
                    if path.is_file():
                        with np.load(path) as old:
                            assert old["baseline_sha"].item() == digest and old["observer_sha"].item() == OBSERVER_SHA
                        continue
                    trace = rollout(study, study.envs[world], episodes, dynamics, mode, base)
                    publish(path, **trace, observer_sha=OBSERVER_SHA, baseline_sha=digest)
                    print(seed, stage, world, mode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("seed", type=int, choices=range(10, 15))
    p.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    run(args.results, args.seed, args.stages, args.probe)
