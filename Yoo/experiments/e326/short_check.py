"""Operate the fixed check-period short comparator as soon as the day-only cost library is ready."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from control_horizons import (COST_KEYS, PROJECT, WORLDS, HistoricalStudy, Selector, compare, fit, inputs,
                              join_history, publish_rollout, replay, save_complete, successor)


def run(root):
    rows = []
    decisions = pd.read_csv(root/PROJECT/"short_control_choices.csv")
    for seed in range(10,15):
        study = HistoricalStudy(seed,root/PROJECT)
        dates = np.asarray(study.dates["check"])
        days, costs, volumes = join_history(root,seed)
        assert all(dates > days[-1]) and successor(days[-1])==dates[0]
        rule = fit(inputs(study,days[:-1]),costs[:,:-1],volumes[:,:-1])["interleaved"]
        plans = [rule]*len(dates)
        readings = inputs(study,dates)
        codes = replay(plans,readings)
        prior = decisions[(decisions.stage=="check") & (decisions.seed==seed)]
        np.testing.assert_array_equal(prior.day, dates)
        np.testing.assert_array_equal(prior.short, codes)
        with (study.out/".operate.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for world in WORLDS:
                dest = study.out/"check"/world/"short.npz"
                dest.parent.mkdir(exist_ok=True,parents=True)
                if not dest.exists():
                    publish_rollout(dest,study,world,dates,Selector(plans),dates,{d:successor(d) for d in dates})
                other = root/"e325_overnight"/f"s{seed}"/"check"/world
                with np.load(dest) as data, np.load(other/"interleaved.npz") as old, np.load(other/"neutral.npz") as base:
                    np.testing.assert_array_equal(data["day"],base["day"])
                    np.testing.assert_array_equal(data["member"],base["member"])
                    np.testing.assert_array_equal(data["readings"],readings)
                    np.testing.assert_array_equal(data["code"],np.repeat(codes,5))
                    np.testing.assert_array_equal(data["tail_day"],base["next_day"])
                    np.testing.assert_array_equal(data["tail_member"],base["member"])
                    actual = {k:np.concatenate((data[k],data["tail_"+k]),axis=1) for k in COST_KEYS}
                    for reference in (old,base):
                        shared = data["code"]==reference["code"]
                        for k in COST_KEYS:
                            np.testing.assert_array_equal(actual[k][shared],reference[k][shared])
                    for measurement in compare(actual,base):
                        rows.append(dict(seed=seed,world=world,method="short",**measurement))
        print(seed, "verified check-period comparator", flush=True)
    table = pd.DataFrame(rows)
    save_complete(table,root/PROJECT/"short_control_check.csv")
    print(table.groupby("horizon").positive.sum().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
