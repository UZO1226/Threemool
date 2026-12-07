"""Record the sensor information available at a single paired decision."""
import argparse
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("e710_pulse", HERE.parent / "e710/pulse.py")
pulse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pulse)
guard = pulse.guard
PROJECT = "e711_paired_state_effect"
FEATURES = ["nh4", "no3", "do1", "do2", "do3", "inflow", "temp", "sin", "cos",
            "prev_air", "nh4_change", "base_command", "available_cut"]
OUTCOMES = ["delta_air", "nh", "do", "mean_nh"]


def features(chosen, obs, trend, base, cut):
    return np.column_stack((obs[chosen, :9], obs[chosen, 10], trend[chosen], base[chosen], cut[chosen]))


def capture(study, dates, world, bank):
    n = len(dates) * 5
    x = np.full((n, len(FEATURES)), np.nan)
    times = np.full(n, -1)

    def record(t, changed, obs, trend, base, cut):
        assert not changed[:n].any()
        chosen = np.flatnonzero(changed)
        rows = chosen - n
        assert (times[rows] == -1).all()
        times[rows] = t
        x[rows] = features(chosen, obs, trend, base, cut)

    direct = []
    episodes, (base, treated), (_, meter) = guard.simulate(
        study, world, dates, bank, first_only_log=direct, before_apply=record)
    actual = meter[:, :, 1].astype(bool)
    np.testing.assert_array_equal(times, np.where(actual.any(1), actual.argmax(1), -1))
    np.testing.assert_allclose(np.nan_to_num(x[:, -1]) / 4, np.stack(direct, 1)[n:].sum(1))
    flags = times >= 0
    assert np.isfinite(x[flags]).all() and np.isnan(x[~flags]).all()
    basic, action = guard.endpoints(base), guard.endpoints(treated)
    np.testing.assert_array_equal(basic[~flags], action[~flags])
    obs = pd.DataFrame(x, columns=FEATURES)
    day, member = zip(*episodes)
    obs = obs.assign(day=day, member=member, world=world, seed=study.seed, t=times)
    return pd.concat([pd.concat((obs.assign(end=end, baseline_air=basic[:, i, 0]),
                                 pd.DataFrame((action-basic)[:, i], columns=OUTCOMES)), axis=1)
                      for i, end in enumerate((95, 120))], ignore_index=True)


def run(root, seed, smoke):
    study = guard.pi.HistoricalStudy(seed, root / PROJECT)
    bank, _ = guard.alarms()
    for part, dates in [("early", list(study.dates["early"])), ("late", list(study.dates["late"])[:-1])]:
        assert len(dates) == (40 if part == "early" else 39)
        if smoke:
            dates = dates[:1]
        chunks = [capture(study, dates, world, bank) for world in ("raw", "refit")]
        frame = pd.concat(chunks, ignore_index=True)
        if part == "early":
            old = pd.read_csv(root / pulse.PROJECT / f"s{seed}/paired.csv")
            keys = ["day","seed","world","member","end"]
            compare = frame.merge(old, on=keys, suffixes=("", "_old"), validate="one_to_one")
            assert len(compare) == len(frame)
            np.testing.assert_array_equal(compare.t, compare.t_old)
            for col in OUTCOMES + ["baseline_air"]:
                # Different batch sizes in the single-date verification can change actor rounding.
                tol = .02 if smoke and col in ("delta_air","baseline_air") else 1e-7
                np.testing.assert_allclose(compare[col], compare[col+"_old"], atol=tol, rtol=0)
        if not smoke:
            temp = study.out / f"{part}.tmp"
            frame.to_csv(temp, index=False)
            temp.replace(study.out / f"{part}.csv")
        print(seed, part, len(dates), "dates verified", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, choices=range(10, 15), required=True)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    run(args.root, args.seed, args.smoke)
