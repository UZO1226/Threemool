"""Transfer two frozen controller bundles across process fits on common later days."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e139"))
import folds
sys.path.insert(0, str(HERE.parent / "e1198"))
from daily_air import ROOT, dates, inference

OUT = Path(os.environ.get("E1201_OUT", ROOT / "e1201"))
TABLES = Path(os.environ.get("E1201_TABLES", HERE))
ARCHIVE = ROOT / "e139/main"
PREFIXES = (108, 148)
ARMS = ("base", "base_risk")


def run_seed(seed):
    torch.set_num_threads(1)
    folds.base.DeviceConfig().select_device(-1)
    calendar, keep = dates(148)
    days = calendar[keep]
    # Preserve the original batch shape for neural network replay. Padding repeats a permitted day.
    padded = np.where(keep, calendar, days[0]).tolist()
    member_rows = np.repeat(keep, 5)
    splits, records = folds.load_days(ARCHIVE / "prefix148/prepared/data.pkl")
    assert list(calendar) == splits["val"]
    day_data = {day: records[day] for day in days}
    for snapshot in PREFIXES:
        folder = ARCHIVE / f"prefix{snapshot}"
        agent = folds.trial.factory("fcsrl", seed, folder/"prepared", folds.base.common.config(66))
        agent.load(folder/f"fcsrl/seed_{seed}/model_final")
        with (folder/f"evaluated/seed_{seed}/risk.pkl").open("rb") as stream:
            selector = folds.study.FastRate(pickle.load(stream))
        policies = (agent, folds.study.LocalPolicy(agent, selector, 0))
        for world in PREFIXES:
            dynamics = folds.trial.fast.FastDynamics(ARCHIVE/f"prefix{world}/prepared/surrogate.pkl")
            folds.old.env = folds.trial.fast.BatchEnv(day_data, dynamics)
            for arm, policy in zip(ARMS, policies):
                air, states = folds.old.rollout(policy, padded, 1000, keep=True)
                air, states = air[member_rows], states[member_rows]
                assert np.isfinite(states).all()
                if snapshot == world == 148:
                    with np.load(folder/f"evaluated/seed_{seed}/{arm}_1000.npz") as ref:
                        np.testing.assert_array_equal(air, ref["air"][member_rows])
                        np.testing.assert_array_equal(states, ref["states"][member_rows])
                np.savez_compressed(OUT/f"p{snapshot}_m{world}_{arm}_{seed}.npz",
                                    days=days, air=air, states=states)
    return seed


def summarize():
    calendar, keep = dates(148)
    days = calendar[keep]
    ref = pd.read_csv(HERE.parent/"e139/replay.csv").query("prefix == 148").set_index("day")
    volume = ref.loc[days, "air_m3"].to_numpy()
    rows, comparisons = [], []
    for world in PREFIXES:
        for arm in ARMS:
            panels = []
            for snapshot in PREFIXES:
                panel = []
                for seed in range(10, 15):
                    with np.load(OUT/f"p{snapshot}_m{world}_{arm}_{seed}.npz") as z:
                        np.testing.assert_array_equal(z["days"], days)
                        air, states = z["air"], z["states"]
                    values = np.column_stack([air.sum(1)*.25, 15*(states[:,:,0]>4).sum(1),
                                              15*(states[:,:,2:].max(2)>2).sum(1)])
                    panel.append(values.reshape(len(days),5,3).mean(1))
                panel = np.stack(panel)
                mean_air = panel[:,:,0].mean()
                panel[:,:,0] *= 100/volume
                rows.append([snapshot, world, arm, mean_air, *panel.mean((0,1))])
                panels.append(panel)
            change = inference(panels[0]-panels[1], days, np.ones(len(days),bool))
            lo, hi = np.percentile(change[1:], [2.5,97.5], axis=0)
            passed = change[0,0] <= -1 and hi[0] < 0 and (hi[1:] <= 0).all()
            comparisons.append([world, arm, *change[0], *lo, *hi, passed])
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, values, columns in [
            ("levels",rows,"policy model arm air_m3 recorded_air_pct nh4_min do_min"),
            ("contrasts",comparisons,"model arm air_pp nh4_min do_min air_lo nh4_lo do_lo air_hi nh4_hi do_hi passed")]:
        frame = pd.DataFrame(values, columns=columns.split())
        frame.to_csv(TABLES/f"{name}.csv", index=False)
        print(frame.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed in pool.map(run_seed, range(10,15)):
            print("completed seed", seed, flush=True)
    summarize()
