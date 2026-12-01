"""Verify, train and evaluate the two-block FCSRL policy at its normal control cadence."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

from profiles import (HistoricalStudy, METHODS, STAGES, WORLDS, choose, evaluate, fit_head,
                      learn, park, publish, rates, target_distribution)


def toy():
    base = np.array([100., 15., 15., 2.])
    costs = np.tile(base, (2, 4, 1))
    costs[0, 1] += [-.5, -15., 0., .01]
    costs[0, 2] += [-8., 0., 15., 0.]
    costs[0, 3] += [-1., 0., 0., .04]
    costs[1,:,0] = 0.
    eligible, labels = target_distribution(costs)
    np.testing.assert_array_equal(eligible, [[1,1,0,1],[1,0,0,0]])
    np.testing.assert_allclose(labels[0], np.array([1., np.e, 0., np.exp(2)]) / (1+np.e+np.exp(2)))
    np.testing.assert_array_equal(labels[1], [1.,0.,0.,0.])
    x = np.array([[-1.], [-1.], [1.], [1.]])
    target = np.eye(4)[[2,2,3,3]]
    h = fit_head(x,target)
    np.testing.assert_array_equal(choose(h,x), [2,2,3,3])
    const = np.empty((2,0))
    np.testing.assert_array_equal(choose(fit_head(const,labels),const), [0,0])
    ids = np.array([2,3])
    np.testing.assert_array_equal(rates(ids,5), [1100,800])
    np.testing.assert_array_equal(rates(ids,6), [800,1100])
    np.testing.assert_array_equal(rates(ids,83), [800,1100])
    np.testing.assert_array_equal(rates(ids,84), [1000,1000])


def probe(results, study):
    toy()
    episodes = park.choices.old.all_episodes(study.dates["fit"], 5)
    for world in WORLDS:
        env = study.envs[world]
        a = evaluate(study, env, episodes, "neutral", None)
        with np.load(results/"e281_flow_memory"/f"s{study.seed}/fit"/world/"baseline.npz") as base:
            for key in ("day","member","air","nh4","max_do"):
                np.testing.assert_array_equal(a[key], base[key])
        assert np.all(a["profile"] == 0)
        print(world, "full neutral fit paths verified", flush=True)
    # A non-neutral pair exercises both halves. Change every future source after the sixth action.
    forced = {"mu":np.empty(0), "sd":np.empty(0), "matrix":np.array([[0.,0.,1.,0.]])}
    days = {day: dict(fields) for day,fields in study.days.items()}
    for day in study.dates["fit"]:
        for key in ("state","exo","frac","air","zone"):
            days[day][key] = days[day][key].copy()
            days[day][key][7:] = 0.
    a = evaluate(study, env, episodes, "constant", forced, limit=7)
    b = evaluate(study, type(env)(days,env.dyn), episodes, "constant", forced, limit=7)
    for key in a:
        np.testing.assert_array_equal(a[key],b[key])
    assert np.all(a["profile"] == 2)
    print("profile order, targets, head fitting and causal prefix verified", flush=True)


def run(root, seed, stages, testing):
    study = HistoricalStudy(seed, root/"e286_paired_profiles")
    if testing:
        probe(root, study)
        return
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        heads = learn(root, study)
        print(seed, "four heads fitted", flush=True)
        for stage in stages:
            episodes = park.choices.old.all_episodes(study.dates[stage],5)
            for world in WORLDS:
                dest = study.out/stage/world
                dest.mkdir(parents=True, exist_ok=True)
                for method in METHODS:
                    target = dest/f"{method}.npz"
                    if not target.is_file():
                        trace = evaluate(study,study.envs[world],episodes,method,heads[method])
                        publish(target,**trace)
                        print(seed,stage,world,method,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10,15))
    p.add_argument("--stages", choices=STAGES, nargs="+", default=STAGES)
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    run(a.root,a.seed,a.stages,a.probe)
