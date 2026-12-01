"""Compare recovery results and paired trajectories to the original exhaustive search."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from time import process_time

import numpy as np

from feedback import AIR_MAX, HistoricalStudy, observer, park, recovery_brake, simulate
from three_step_recovery import accelerate_recovery


def threshold_cases():
    # Four known trajectories: equality, a nonmonotonic feasible grid, failure at step two or three.
    limit = 3.5
    above = np.nextafter(limit, np.inf)

    def predict(x, members, n_states):
        elapsed = x[:, 1]
        first_flow = np.where(elapsed == 0, x[:, 14], x[:, 2])
        case = x[:, 5]
        fail_second = (case == 2) & (elapsed == 1)
        fail_third = ((case == 3) | ((case == 1) & (first_flow != 6))) & (elapsed == 2)
        target = x[:, :5].copy()
        target[:, 0] = np.where(fail_second | fail_third, above, limit)
        target[:, 1] = elapsed + 1
        target[:, 2] = first_flow
        return (target - x[:, :5])[:, :n_states]

    guard = SimpleNamespace(grid=np.array([0., 3000., 6000., 9000.]), recover=(3, limit),
                            _predict=predict, dyn=SimpleNamespace(hi=np.full(5, 100.)))
    exo = np.zeros((4, 1, 9))
    exo[:, 0, 0] = np.arange(4)
    frac = np.zeros((4, 1, 5))
    frac[:, 0, 0] = 1.
    env = SimpleNamespace(x={"exo": exo, "frac": frac}, prev_zone=np.zeros((4, 5)),
                          t=0, member=np.arange(4))
    obs = np.zeros((4, 5))
    reference = park.MinAirBrake._recover_air(guard, obs, env)
    np.testing.assert_array_equal(reference, [0., 6000., np.nan, np.nan])
    np.testing.assert_array_equal(accelerate_recovery(guard, AIR_MAX)._recover_air(obs, env), reference)


def check(results):
    threshold_cases()
    folder = results / "e283_water_feedback"
    study = HistoricalStudy(10, folder)
    dynamics = observer(results)

    # Check original and accelerated recovery, including first-grid, later-grid, and infeasible returns.
    env = study.envs["refit"]
    episodes = park.choices.old.all_episodes(study.dates["early"], 5)
    env.reset(episodes)
    original = park.brake(study.forecast)
    accelerated = recovery_brake(study.forecast)
    counts = np.zeros(3, dtype=int)
    for t in (0, 25, 67):
        env.t = t
        env.state = env.x["state"][:, t]
        env.prev_air = env.x["air"][:, max(t-1, 0)]
        env.prev_zone = env.x["zone"][:, max(t-1, 0)]
        observed = env.obs()
        air = accelerated._recover_air(observed, env)
        np.testing.assert_array_equal(air, original._recover_air(observed, env))
        counts += [(air == 0).sum(), (air > 0).sum(), np.isnan(air).sum()]
    assert (counts > 0).all()
    print("Exact recovery on measured states; first, later grid, infeasible", counts.tolist(), flush=True)

    # The old archives include the exact 95-step guard, controller, observer, and physical outcomes.
    for stage, world, method in (("check", "raw", "last"), ("early", "refit", "cumulative")):
        episodes = park.choices.old.all_episodes(study.dates[stage], 5)
        trial = simulate(study, study.envs[world], episodes, dynamics, method, guard_factory=recovery_brake)
        archive = folder / "s10" / stage / world / f"{method}.npz"
        with np.load(archive) as expected:
            assert set(trial) == set(expected.files) - {"observer_sha"}
            for key, data in trial.items():
                np.testing.assert_array_equal(data, expected[key])
        print(stage, world, method, "exact archived transitions", trial["allowed"].size, flush=True)


def benchmark(results):
    folder = results / "e283_water_feedback"
    study = HistoricalStudy(10, folder)
    dynamics = observer(results)
    episodes = park.choices.old.all_episodes(study.dates["early"], 5)
    args = (study, study.envs["refit"], episodes, dynamics, "cumulative")
    methods = {"exhaustive": park.brake, "shortened": recovery_brake}
    for factory in methods.values():
        simulate(*args, limit=1, guard_factory=factory)
    with np.load(folder / "s10/early/refit/cumulative.npz") as archive:
        expected = {k: archive[k] for k in archive.files if k != "observer_sha"}
    for name in ("exhaustive", "shortened", "shortened", "exhaustive"):
        start = process_time()
        trial = simulate(*args, limit=8, guard_factory=methods[name])
        seconds = process_time() - start
        for key, x in expected.items():
            np.testing.assert_array_equal(trial[key], x if x.ndim == 1 else x[:, :8])
        print(name, "CPU seconds", seconds, "exact archived transitions", trial["allowed"].size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        benchmark(args.results)
    else:
        check(args.results)
