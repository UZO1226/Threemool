"""Evaluate an initial-state control variate in a daily selected-action policy."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from oracle import run as check_bound
from daily_policy import COLS, SCHEDULES, WORLDS, check_performance, library, operate, read_paths
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e30"))
from darrow_env import load_days

MODES = ("current", "previous", "uncorrected")


def features(days, records):
    rows = []
    for day in days:
        state = records[day]["state"][0]
        inflow, temperature = records[day]["exo"][0, :2]
        rows.append([state[0], state[2:5].max(), inflow, temperature])
    return np.array(rows)


def predictor(x, y, xcheck):
    center, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.)
    z = (x - center) / sd
    reg = Ridge(alpha=6).fit(z, y)
    beta = np.linalg.solve(z.T @ z + 6*np.eye(x.shape[1]), z.T @ (y-y.mean(axis=0)))
    np.testing.assert_allclose(reg.coef_.T, beta, atol=1e-8, rtol=1e-9)
    check_mean = reg.predict((xcheck - center)/sd).mean(axis=0)

    def offset(values):
        return reg.predict((values - center)/sd) - check_mean
    np.testing.assert_allclose(offset(xcheck).mean(axis=0), 0., atol=1e-9)
    return offset


def calibrate(base, records):
    dates, targets = {}, {}
    for stage in ("fit", "check"):
        by_model = []
        for world in WORLDS:
            day, record = read_paths(base, stage, world, np.zeros(3))
            np.testing.assert_array_equal(dates.setdefault(stage, day), day)
            by_model.append(record.mean(axis=1))
        targets[stage] = np.mean(by_model, axis=0)
    name = "_".join(float(0).hex() for _ in range(3)) + ".npz"
    for stage in ("early", "late"):
        with np.load(base / stage / "raw" / name) as archive:
            dates[stage] = np.unique(archive["day"])
        assert len(dates[stage]) == 40
    assert len(set(dates["fit"]) | set(dates["check"])) == 24
    assert dates["fit"][-1] < dates["check"][0] < dates["early"][0]
    x = {s: features(d,records) for s,d in dates.items()}
    offset = predictor(np.concatenate([x["fit"], x["check"]]),
                       np.concatenate([targets["fit"], targets["check"]]), x["check"])
    return {s: offset(x[s]) for s in ("early","late")}


def run(root, out):
    possible = check_bound(root,out)
    if possible.sum() < 4:
        print("Portfolio upper bound rules out the target", possible.sum(), flush=True)
        return
    prep = root / "e139/main"
    _, first = load_days(prep/"prefix108/prepared/data.pkl")
    _, later = load_days(prep/"prefix148/prepared/data.pkl")
    records = {**later, **first}
    earlier = pd.read_csv(root/"e269_daily/metrics.csv").query("mode=='adaptive'").set_index(["seed","period","world"])
    old_joint = pd.read_csv(root/"e269_daily/joint.csv").query("mode=='adaptive'").set_index(["seed","period"])
    metrics, joint, errors = [], [], []
    for seed in range(10,15):
        _, paths = library(root, seed)
        g = calibrate(root/f"e264_head/s{seed}", records)
        prior = np.stack([paths["check",w] for w in WORLDS]).mean(axis=(0,1,2))
        for i, period in enumerate(("early","late")):
            draws = np.random.default_rng(269000+10*seed+i).random((40,SCHEDULES,5))
            both = {mode: np.ones(SCHEDULES, bool) for mode in MODES}
            offsets = dict(current=g[period], previous=np.vstack([np.zeros(3),g[period][:-1]]),
                           uncorrected=np.zeros((40,3)))
            for world in WORLDS:
                data = paths[period,world]
                base = data[20:,:,0].mean(axis=(0,1))
                for mode in MODES:
                    actual, _, _ = operate(prior, data, draws, "adaptive", offsets[mode])
                    delta, saving, passed = check_performance(actual.mean(axis=0),base)
                    flags = check_performance(actual,base)[2]
                    both[mode] &= flags
                    if mode == "uncorrected":
                        ref = earlier.loc[(seed,period,world)]
                        np.testing.assert_allclose([*delta,saving,flags.mean()], [ref.air,ref.nh,ref.do,ref.saving_pct,
                                                                                  ref.schedule_success], atol=1e-9,rtol=0)
                    metrics.append(dict(seed=seed,period=period,world=world,mode=mode,saving_pct=saving,
                                        **dict(zip(COLS,delta)),passed=passed,schedule_success=flags.mean()))
                    err = prior[0]+offsets[mode][20:]-data[20:,:,0].mean(axis=1)
                    for k, metric in enumerate(COLS):
                        errors.append(dict(seed=seed,period=period,world=world,mode=mode,metric=metric,
                                           mae=np.abs(err[:,k]).mean(),mse=(err[:,k]**2).mean()))
            for mode in MODES:
                n = both[mode].sum()
                if mode == "uncorrected":
                    assert n == old_joint.loc[(seed,period)].joint_schedules
                joint.append(dict(seed=seed,period=period,mode=mode,joint_schedules=n,joint_probability=n/SCHEDULES))
        print("Completed initial-load policy comparison",seed,flush=True)
    m,j=pd.DataFrame(metrics),pd.DataFrame(joint)
    keys=["seed","mode"]
    v=m.groupby(keys).passed.all().rename("mean_pass").to_frame()
    v["schedule_pass"]=j.assign(passed=j.joint_probability>=.8).groupby(keys).passed.all()
    v["passed"]=v.all(axis=1)
    for name,frame in (("metrics",m),("joint",j),("prediction",pd.DataFrame(errors)),("verdict",v.reset_index())):
        frame.to_csv(out/(name+".csv"), index=False)
    print(v.groupby("mode").passed.sum())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.root,a.out)
