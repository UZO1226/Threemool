"""Compare forecast and realized airflow within and after the fixed directly simulated intervention."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from inflow_update import PARENT, PROJECT, STAGES, HistoricalStudy
from profile_results import save_complete
from run_adjusted import await_path
from scenario_inputs import scenario_record
from verify_donor_replay import run_pair


def replay(root, seed, stage, wait, first_only):
    timing = root / PROJECT / f"air_timing_{stage}.csv"
    await_path(timing, wait)
    rows = pd.read_csv(timing)
    active = rows[(rows.seed == seed) & (rows.method == "current_start") & (rows.code != 0)]
    study = HistoricalStudy(seed, root / PARENT)
    target = root / PROJECT / f"s{seed}"
    written = []
    for row in (active.head(1) if first_only else active).itertuples():
        source = study.out / "forecasts" / stage
        with np.load(source / f"{row.day}_choice.npz") as choice:
            assert choice["current_start"] == row.code
            chosen = choice["neighbors"]
            opening = choice["opening"]
        folder = target / "direct_air_replay" / stage / row.world
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{row.day}.csv"
        with (folder / ".replay.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.is_file():
                with np.load(source / f"{row.day}_current_start_{row.world}.npz") as forecast:
                    np.testing.assert_array_equal(forecast["neighbors"], chosen)
                    np.testing.assert_array_equal(forecast["opening"], opening)
                    assert row.day not in chosen and (stage == "fit" or (chosen < row.day).all())
                    records = {f"q00s{i}":scenario_record(opening,study.days[d]["exo"],study.days[d]["frac"])
                               for i,d in enumerate(chosen)}
                    estimated, base, changed = run_pair(study, row.world, records, list(records), row.code)
                    np.testing.assert_allclose(estimated, forecast["delta"][:,:,row.code].reshape(20,4),rtol=0,atol=1e-9)
                    np.testing.assert_allclose(.25*base["air"].sum(axis=1), forecast["volume"].ravel(),rtol=0,atol=1e-9)
                    start = 12 * ((row.code-1)//3)
                    np.testing.assert_array_equal(changed["air"][:,:start],base["air"][:,:start])
                    diff = .25*(base["air"] - changed["air"])
                    during = diff[:, start:start+12].sum(axis=1).mean()
                    after = diff[:, start+12:].sum(axis=1).mean()
                    np.testing.assert_allclose(during+after, estimated[:,0].mean(),rtol=0,atol=1e-9)
                result = dict(seed=seed, stage=stage, world=row.world, day=row.day, code=row.code,
                              predicted_during=during, predicted_after=after,
                              measured_during=row.during_m3, measured_after=row.after_m3)
                save_complete(pd.DataFrame([result]), path)
            stored = pd.read_csv(path)
            assert len(stored)==1 and stored.code.item()==row.code and stored.day.item()==row.day
            np.testing.assert_allclose(stored[["measured_during","measured_after"]].to_numpy()[0],
                                       [row.during_m3,row.after_m3],rtol=0,atol=1e-9)
            written.append(stored)
    if written and not first_only:
        save_complete(pd.concat(written),target / f"direct_air_replay_{stage}.csv")
    print(seed, stage, len(written), "matched and verified forecast decompositions", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, required=True, choices=range(10,15))
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--first", action="store_true")
    p.add_argument("--wait", action="store_true")
    a=p.parse_args()
    replay(a.root,a.seed,a.stage,a.wait,a.first)
