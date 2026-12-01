"""Fit four matched cost-to-go heads and evaluate each one in closed loop."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

from day_costs import (HistoricalStudy, PROJECT, STAGES, WORLDS, collect, daily_labels, evaluate, learn,
                       park, publish, validate_pair)


def probe(root, study):
    # Costs are volume, two exceedance durations and the sum of NH4 samples.
    short = np.tile([250., 15., 30., 570.],(2,4,1))
    short[0,1] += [-10,0,0,4.75]
    short[0,2] += [-5,0,15,0]
    short[0,3] += [-10,0,0,4.75]
    end = short.copy()
    end[0,1] += [11,0,0,0]
    end[0,3,3] += .01
    volume = np.array([1000.,0.])
    a, weights = daily_labels(short,volume)
    b, _ = daily_labels(end,volume)
    np.testing.assert_array_equal(a,[[1,1,0,1],[1,0,0,0]])
    np.testing.assert_array_equal(b,[[1,0,0,0],[1,0,0,0]])
    denom = 1+2*np.exp(2.)
    np.testing.assert_allclose(weights[0],[1/denom,np.exp(2.)/denom,0,np.exp(2.)/denom])
    np.testing.assert_array_equal(weights[1],[1.,0.,0.,0.])
    with np.load(root/"e286_paired_profiles"/f"s{study.seed}/head_soft_actor.npz") as f:
        anchor = dict(f)
    pair = [collect(root,study,"raw",prefix,anchor,starts=(0,12,72)) for prefix in ("neutral","visited")]
    validate_pair(*pair)
    assert np.any(pair[0]["hidden"][pair[0]["step"]==12] != pair[1]["hidden"][pair[1]["step"]==12])
    print("Historical raw physical replay, three branching times and daily units verified", flush=True)


def run(root, seed, testing, stages):
    study = HistoricalStudy(seed,root/PROJECT)
    if testing:
        probe(root,study)
        return
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        heads = learn(root,study)
        for stage in stages:
            episodes = park.choices.old.all_episodes(study.dates[stage],5)
            for world in WORLDS:
                dest = study.out/stage/world
                dest.mkdir(parents=True,exist_ok=True)
                for method, head in heads.items():
                    path = dest/f"{method}.npz"
                    if not path.is_file():
                        trace = evaluate(study,study.envs[world],episodes,"soft_actor",head)
                        publish(path,**trace)
                    print(seed,stage,world,method,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--probe",action="store_true")
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    a = p.parse_args()
    run(a.root,a.seed,a.probe,a.stages)
