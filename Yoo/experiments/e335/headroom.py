"""Find the least possible endpoint exceedance after a frozen pulse prefix."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIELDS = ("prefix", "reference_remaining", "candidate_remaining", "minimum", "actual")
ARMS = {"original": ("e325_overnight", "interleaved"), "conditional": ("e332_bounded_cuts", "conditional"),
        "recovery": ("e334_recovery_cap", "estimated")}


def remaining(path, baseline, code, length, end, threshold):
    active = code > 0
    cut = np.where(active, 6*((code-1)//3)+length, end)
    assert (cut <= end).all()
    pre = np.arange(end)[None, :] < cut[:, None]
    trial, ref = path[:, :end] > threshold, baseline[:, :end] > threshold
    a, b = (trial & pre).sum(1), (ref & pre).sum(1)
    actual_tail, baseline_tail = (trial & ~pre).sum(1), (ref & ~pre).sum(1)
    prefix = a-b
    lower = prefix-baseline_tail
    observed = trial.sum(1)-ref.sum(1)
    np.testing.assert_array_equal(observed, lower+actual_tail)
    # Independently replace all post-branch observations and count exceedances.
    direct = path[:, :end].copy()
    for i, n in enumerate(cut):
        direct[i, n:] = 0.
    np.testing.assert_array_equal((direct>threshold).sum(1)-ref.sum(1), lower)
    output = np.column_stack((prefix,baseline_tail,actual_tail,lower,observed))*15
    np.testing.assert_array_equal(output[~active], 0)
    return output


def probe():
    base = np.zeros((3, 18))
    trial = base.copy()
    trial[0, 5:8] = [4., 4.001, 5.]
    base[0, 12] = 5.
    trial[1, 5] = 5.
    base[2, 6] = trial[2, 6] = 5.
    ids = np.array([1, 1, 0])
    actual = remaining(trial, base, ids, 6, 18, 4)
    np.testing.assert_array_equal(actual, [[0,15,30,-15,15],[15,0,0,15,15],[0,0,0,0,0]])
    np.testing.assert_array_equal(remaining(trial, base, ids, 12, 18, 4)[0], [30,15,0,15,15])


def run(root):
    old = pd.read_csv(HERE.parent/"e332/metrics.csv")
    new = pd.read_csv(HERE.parent/"e334/metrics.csv")
    expected = pd.concat((old[old.arm.isin(("original","conditional"))],
                          new[new.arm=="estimated"].assign(arm="recovery"))).set_index(["seed","stage","world","arm","horizon"])
    days = []
    for seed in range(10, 15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell = Path(f"s{seed}")/stage/world
                with np.load(root/"e325_overnight"/cell/"neutral.npz") as f:
                    base = dict(f)
                common_code = None
                for arm, (project,name) in ARMS.items():
                    with np.load(root/project/cell/(name+".npz")) as f:
                        trace = dict(f)
                    for key in ("day","member"):
                        np.testing.assert_array_equal(trace[key], base[key])
                    dates, code = trace["day"][::5], trace["code"]
                    np.testing.assert_array_equal(trace["day"], np.repeat(dates,5))
                    np.testing.assert_array_equal(trace["member"], np.tile(np.arange(5),len(dates)))
                    np.testing.assert_array_equal(code,np.repeat(code[::5],5))
                    if common_code is not None:
                        np.testing.assert_array_equal(code,common_code)
                    common_code = code
                    if arm == "conditional":
                        prefix_trace = trace
                    if arm == "recovery":
                        end = np.where(code>0,6*((code-1)//3)+12,120)
                        prefix = np.arange(120) < end[:,None]
                        for signal in ("nh4","max_do","air"):
                            np.testing.assert_array_equal(trace[signal][prefix],prefix_trace[signal][prefix])
                    for n in (6,12):
                        for horizon,end in (("day",95),("total",120)):
                            row = expected.loc[(seed,stage,world,arm,horizon)]
                            for var, key, limit in (("nh","nh4",4.),("do","max_do",2.)):
                                values = remaining(trace[key],base[key],code,n,end,limit)
                                daily = values.reshape(len(dates),5,len(FIELDS)).mean(1)
                                np.testing.assert_allclose(daily[:,-1].mean(), row[var], atol=1e-10, rtol=0)
                                for day, action, v in zip(dates,code[::5],daily,strict=True):
                                    days.append(dict(seed=seed,stage=stage,world=world,arm=arm,minutes=n*15,
                                                     horizon=horizon,measure=var,day=day,code=action,**dict(zip(FIELDS,v))))
    detail = pd.DataFrame(days)
    detail.to_csv(HERE/"dates.csv",index=False)
    keys = ["seed","stage","world","arm","minutes","horizon","measure"]
    group = detail.groupby(keys)
    summary = group[list(FIELDS)].mean()
    summary["days_impossible"] = (detail.minimum>0).groupby([detail[k] for k in keys]).sum()
    summary["impossible"] = summary.minimum>0
    summary.reset_index().to_csv(HERE/"bounds.csv",index=False)
    six = pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    focus = summary.reset_index().query("stage=='fit' and horizon=='total'").merge(six,on=["seed","world"])
    focus.to_csv(HERE/"six_conditions.csv",index=False)
    print(focus.query("arm=='conditional' and minutes==180 and measure=='nh'").to_string(index=False))
    print(summary.groupby(["arm","minutes","measure","horizon"]).impossible.sum().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    probe()
    run(args.root)
