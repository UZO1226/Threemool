"""Verify the frozen rule by accepting or declining in the simulator before the command."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e712"))
from selector import FEATURES, KEYS, PROJECT, decide
from capture import features, guard


def verify(root, seed):
    rules = joblib.load(root / PROJECT / "selector.joblib")
    study = guard.pi.HistoricalStudy(seed, root / PROJECT)
    dates = list(study.dates["late"])[:-1]
    source = pd.read_csv(study.out / "late.csv")
    saved = pd.read_csv(HERE / "decisions.csv").query("seed==@seed").set_index(KEYS)
    bank, _ = guard.alarms()
    audit = []
    for world in ("raw", "refit"):
        subset = source[(source.end == 120) & (source.world == world)]
        index = pd.MultiIndex.from_frame(subset[KEYS])
        expected = saved.loc[index]
        n = len(expected)
        seen = np.zeros(n, bool)
        cuts = np.zeros(n, bool)

        def accept(t, changed, obs, trend, base, cut):
            chosen = np.flatnonzero(changed)
            rows = chosen - n
            assert (rows >= 0).all() and not seen[rows].any()
            seen[rows] = True
            x = features(chosen, obs, trend, base, cut)
            np.testing.assert_allclose(x, subset.iloc[rows][FEATURES], rtol=1e-12, atol=1e-9)
            np.testing.assert_array_equal(expected.iloc[rows].t, t)
            take, _ = decide(rules, x)
            cuts[rows] = take
            return take

        _, (base, trial), (_, meter) = guard.simulate(study, world, dates, bank, first_only_log=[], accept_first=accept)
        np.testing.assert_array_equal(seen, expected.t >= 0)
        np.testing.assert_array_equal(cuts, expected.selected)
        np.testing.assert_array_equal(meter[:, :, 1].sum(1), cuts.astype(int))
        delta = guard.endpoints(trial) - guard.endpoints(base)
        for j, end in enumerate((95, 120)):
            full = source[(source.end == end) & (source.world == world)].set_index(KEYS).loc[index]
            expected_delta = full[["delta_air","nh","do","mean_nh"]].to_numpy() * cuts[:, None]
            err = abs(delta[:, j] - expected_delta)
            np.testing.assert_allclose(err, 0, atol=1e-7, rtol=0)
            audit.append(dict(world=world, end=end, paths=n, considered=seen.sum(), selected=cuts.sum(),
                              max_abs_error=err.max()))
    name = "live_check.csv" if seed == 10 else f"live_check_s{seed}.csv"
    pd.DataFrame(audit).to_csv(HERE / name, index=False)
    print(pd.DataFrame(audit))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, choices=range(10, 15), default=10)
    args = cli.parse_args()
    verify(args.root, args.seed)
