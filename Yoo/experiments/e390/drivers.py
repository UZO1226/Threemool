"""Hold the process observer fixed and supply realized external inputs to its forecast."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e388"))
import forecast_day as online

MODES = ("hold", "exo", "allocation", "both")
PROJECT = "e390_realized_drivers"
pi, value = online.pi, online.value


def paths(env, rows, t):
    exo, fraction = (env.x[name][rows, t:95] for name in ("exo", "frac"))
    angle = np.arctan2(exo[:, :1, 2], exo[:, :1, 3]) + np.arange(95-t)*2*np.pi/96
    np.testing.assert_allclose(exo[:, :, 2], np.sin(angle), atol=1e-8, rtol=0)
    np.testing.assert_allclose(exo[:, :, 3], np.cos(angle), atol=1e-8, rtol=0)
    return exo, fraction


def collect(root, seed):
    study = pi.HistoricalStudy(seed, root / PROJECT)
    dyn = online.project.quality.observer(root)
    guard = pi.recovery_brake(study.forecast)
    for world in value.WORLDS:
        dest = study.out / (world + ".npz")
        if dest.exists():
            continue
        day, member, codes, arms = value.directions.load(root, seed, "check", world)
        starts = np.where(codes, 6*((codes-1)//3)+12, 120)
        env = study.envs[world]
        out = np.zeros((len(day), len(MODES), 4, 2))
        seen = np.zeros(len(day), int)
        def inspect(t, obs, log, base, goal, candidate, available):
            rows = np.flatnonzero(starts == t)
            if len(rows):
                assert env.t == t < 95
                move = np.where(available[rows], candidate[rows]-base[rows], 0.)
                first = base[rows, None] + np.column_stack((np.zeros(len(rows)), np.minimum(move, 0.),
                                                           np.maximum(move, 0.), move))
                np.testing.assert_array_equal(first, np.column_stack([arms[a][rows,t,0] for a in value.NAMES]))
                exo, frac = paths(env, rows, t)
                for j, mode in enumerate(MODES):
                    out[rows,j] = online.forecast(
                        study.agent, dyn, guard, obs[rows], exo[:,0], frac[:,0], env.prev_zone[rows],
                        first, 95-t, exo_path=exo if mode in ("exo","both") else None,
                        frac_path=frac if mode in ("allocation","both") else None)
                seen[rows] += 1
            return np.zeros(len(codes), bool)
        trace, _ = pi.simulate(study, world, study.dates["check"], codes, "both", initial_pulse=False,
                               recovery_switch=inspect)
        np.testing.assert_array_equal(trace, arms["off"])
        np.testing.assert_array_equal(seen, (codes>0).astype(int))
        with np.load(root / online.PROJECT / f"s{seed}" / (world+".npz")) as previous:
            for name, arr in (("day",day), ("member",member), ("code",codes)):
                np.testing.assert_array_equal(previous[name], arr)
            np.testing.assert_allclose(previous["projections"], out[:,0], atol=1e-7, rtol=0)
        pi.publish(dest, day=day, member=member, code=codes, projections=out)
        print(seed, world, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10,15))
    args = p.parse_args()
    collect(args.root, args.seed)
