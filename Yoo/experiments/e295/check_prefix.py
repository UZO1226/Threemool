"""Audit three-hour decisions on the first eight frozen fit mornings without scoring future outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inflow_update import (METHODS, PARENT, PROJECT, HistoricalStudy, InflowSchedule, archived_inflow,
                           evaluate, morning, park)
from profile_results import save_complete
from score_update import audit_day


def check(root, seed):
    study = HistoricalStudy(seed, root / PROJECT)
    dates = study.dates["fit"][:8]
    episodes = park.choices.old.all_episodes(dates, 5)
    parent = root / PARENT / f"s{seed}" / "forecasts/fit"
    with np.load(root / "e292_calendar_coverage" / f"s{seed}" / "model_all_84.npz") as model:
        donors = {d: np.stack([archived_inflow(study.days[d], t) for t in (0, 12)]) for d in model["day"]}
        data = morning(root, seed, dates, "fit", model, donors, False)
        env = study.envs["raw"]
        neutral = evaluate(study, env, episodes, "neutral", None, limit=13)
        rows = []
        for method in METHODS:
            control = InflowSchedule(method, data)
            trace = evaluate(study, env, episodes, method, None, limit=13, select_profile=control)
            for key in ("air", "nh4", "max_do"):
                np.testing.assert_array_equal(trace[key][:, :12], neutral[key][:, :12])
            for i, day in enumerate(dates):
                real = archived_inflow(study.days[day], 12)
                np.testing.assert_array_equal(real, control.inflow[i])
                weights, code = audit_day(model, study.days, parent, day, method, real)
                np.testing.assert_allclose(control.weights[i], weights, rtol=0, atol=1e-13)
                np.testing.assert_array_equal(control.codes[5*i:5*i+5], np.full(5, code))
                rows.append(dict(seed=seed, day=day, method=method, code=code, effective_paths=1/sum(weights**2)))
    save_complete(pd.DataFrame(rows), study.out / "first_eight_decisions.csv")
    print(seed, len(rows), "three-hour choices independently reproduced", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10, 15))
    args = p.parse_args()
    check(args.root, args.seed)
