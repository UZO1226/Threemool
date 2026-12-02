"""Measure the date-specific opportunities retained after deferring the first intervention slot."""
import fcntl

import numpy as np
import pandas as pd

from inflow_update import ALLOWED, PROJECT, WORLDS
from prescribe import by_date, objective
from profile_results import save_complete
from run_stopping import baseline, check_path, options
from verify_common import choose


def compare(root, seed, stage, tables):
    out = root / PROJECT / f"s{seed}"
    # Actual decisions for all policies must already have been operated and audited by the caller.
    for world in WORLDS:
        assert (out / stage / world / "uniform_late.npz").is_file()
    actual = by_date(tables)
    cost, volume, days = actual["cost"], actual["volume"], actual["day"]
    sets = {"full": np.arange(22), "after_three_hours": ALLOWED}
    ids = {}
    for name, available in sets.items():
        subset = cost[:, :, available]
        ids[name] = available[objective(subset, volume)]
        exhaustive = [available[choose(subset, volume, [i], False)] for i in range(len(days))]
        np.testing.assert_array_equal(ids[name], exhaustive)
    same = np.isin(ids["full"], ALLOWED)
    np.testing.assert_array_equal(ids["after_three_hours"][same], ids["full"][same])
    for world, table in zip(WORLDS, tables):
        file = root / "e291_common_schedule" / f"s{seed}" / stage / world / "common_oracle.npz"
        with np.load(file) as trace:
            chosen = check_path(trace, table, baseline(root, seed, stage, world), options(table["delta"]))
            np.testing.assert_array_equal(chosen, np.repeat(ids["full"],5))
    selected = slice(-20, None) if stage in ("early","late") else slice(None)
    chosen_effects = {}
    worst = {}
    for name, codes in ids.items():
        effects = cost[:, np.arange(len(days)), codes]
        worst[name] = (100 * effects[..., 0] / volume).min(axis=0)
        chosen_effects[name] = effects
    assert (worst["after_three_hours"] <= worst["full"] + 1e-10).all()
    rows = []
    for name, effects in chosen_effects.items():
        for j, world in enumerate(WORLDS):
            gain, nh, oxy, level = effects[j, selected].mean(axis=0)
            pct = 100 * gain / volume[j, selected].mean()
            air_pass = pct >= .5 if stage in ("early", "late") else pct > 0
            rows.append(dict(seed=seed, stage=stage, world=world, options=name,
                             dates=len(days[selected]), active=int(np.count_nonzero(ids[name][selected])),
                             first_slot_best=int(np.count_nonzero(~same[selected])),
                             mean_daily_min_pct=worst[name][selected].mean(),
                             saving_pct=pct, nh_minutes=nh, do_minutes=oxy, mean_nh4=level,
                             strong=bool(air_pass and nh<=0 and oxy<=0 and level<=.05)))
    frame = pd.DataFrame(rows)
    with (out / ".opportunity.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        save_complete(frame, out / f"opportunity_{stage}.csv")
    return frame
