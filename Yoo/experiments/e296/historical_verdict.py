"""Reconcile both historical 12-day periods with the physical air and water traces."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from matched_interventions import MEASURES, physical_days
from run_terminal import METHODS, PROJECT, SOURCES, WORLDS
from profile_results import save_complete


def verify_period(root, seed, stage):
    folder = root / PROJECT / f"s{seed}"
    rows = pd.read_csv(folder / f"physical_{stage}.csv")
    operated = pd.read_csv(folder / f"operated_{stage}.csv")
    dates = sorted(operated.day.unique())
    assert len(dates) == 12 and len(operated) == 120
    assert not operated.duplicated(["world", "method", "day"]).any()
    assert (operated.groupby(["method", "day"]).code.nunique() == 1).all()
    rows = rows.set_index(["world", "method"], verify_integrity=True)
    assert len(rows) == 10
    for world in WORLDS:
        rel = Path(f"s{seed}") / stage / world
        base = physical_days(root / "e281_flow_memory" / rel / "baseline.npz", dates)
        for method in METHODS:
            actual = physical_days(root / SOURCES[method] / rel / f"{method}.npz", dates)
            effects = (actual - base) * [-1,1,1,1]
            daily = operated[(operated.world == world) & (operated.method == method)].set_index("day").loc[dates]
            np.testing.assert_allclose(effects, daily[MEASURES], atol=1e-9, rtol=0)
            saved, nh, oxygen, level = effects.mean(axis=0)
            pct = 100 * saved / base[:,0].mean()
            row = rows.loc[(world, method)]
            assert row.seed == seed and row.stage == stage and row.dates == 12
            np.testing.assert_allclose([pct,saved,nh,oxygen,level],
                row[["saving_pct","saved_m3","nh","do","mean_nh4"]].to_numpy(float), atol=1e-9, rtol=0)
            assert bool(pct > 0 and nh <= 0 and oxygen <= 0 and level <= .05) == row.strong
    return rows.reset_index()


def report(root):
    out = root / PROJECT
    frames = [verify_period(root,s,t) for s in range(10,15) for t in ("fit","check")]
    measured = pd.concat(frames, ignore_index=True)
    joint = measured.groupby(["method","seed","stage"]).strong.all().unstack("stage")
    joint["both_periods"] = joint.fit & joint.check
    assert len(joint) == 25
    save_complete(joint.reset_index(), out / "historical_verdict.csv")
    save_complete(measured[measured.stage == "check"], out / "check_physical.csv")
    print(joint.groupby("method").sum().to_string(),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
