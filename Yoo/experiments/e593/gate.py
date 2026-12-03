"""Predict the paired benefit of reversing the first delivered flow."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e591 import stump

tree = stump.tree
PROJECT = "e593_first_flow_contrast"
KEEP = tree.Rule(-1, 0., 0, 0)


def losses(costs, neutral):
    delta = costs.copy()
    delta[..., 0] *= 100 / neutral[:, None, :, 0]
    standardized = (delta - tree.LIMIT) / tree.SCALE
    return standardized.max(axis=(-1, -2))


def directions(x, parent, base_policy):
    program = base_policy.predict(x)
    high = np.where(program < 8, parent % 2, program >= 16).astype(int)
    return program, high, np.column_stack((x, high))


def benefit(loss, high):
    best = loss[:, 8:].reshape(-1, 2, 8).min(axis=2)
    r = np.arange(len(high))
    return best[r, high] - best[r, 1-high]


def monday(date):
    return date - (int(date.astype(int)) + 3) % 7


def fit(histories, date, blocked, parent, base_policy):
    samples = []
    last_dates = []
    for h in histories:
        rows = h.rows[(h.day+1 < monday(date)) & ~np.isin(h.day,blocked) & (h.early_x[:,5] != 0)]
        if not len(rows):
            return KEEP, KEEP, ""
        days = h.day[rows]
        distinct, inverse, count = np.unique(days, return_inverse=True, return_counts=True)
        _, high, x = directions(h.early_x[rows], parent, base_policy)
        loss = losses(h.program_cost(parent)[rows], h.off[rows])
        weighted = benefit(loss, high) / (len(distinct) * count[inverse] * len(histories))
        samples.append((days,x,weighted))
        last_dates.append(distinct[-1])
    change = int(sum(w.sum() for _,_,w in samples) > 1e-12)
    const = tree.Rule(-1, 0., change, change)
    best = const
    best_gain = sum(w.sum()*change for _,_,w in samples)
    for col in range(samples[0][1].shape[1]):
        values = np.concatenate([x[:,col] for _,x,_ in samples])
        thresholds = np.r_[np.quantile(values,[.25,.5,.75]), 0.] if col in (5,6) else np.quantile(values,[.25,.5,.75])
        for threshold in np.unique(thresholds):
            sides = [x[:,col] <= threshold for _,x,_ in samples]
            if any(min(len(np.unique(days[side])),len(np.unique(days[~side]))) < 2
                   for (days,_,_),side in zip(samples,sides)):
                continue
            left = sum(w[side].sum() for (_,_,w),side in zip(samples,sides))
            right = sum(w[~side].sum() for (_,_,w),side in zip(samples,sides))
            gain = max(0,left) + max(0,right)
            if gain > best_gain + 1e-12:
                best = tree.Rule(col, float(threshold), int(left>1e-12), int(right>1e-12))
                best_gain = gain
    return const,best,str(max(last_dates))


def run(root, seed, pilot):
    saved = pd.read_csv(stump.HERE/"decisions.csv",float_precision="round_trip").query("seed==@seed and method=='free_tree'")
    reference = pd.read_csv(stump.HERE/"metrics.csv").query("seed==@seed and method=='free_tree'")
    histories = [stump.History(root,seed,w) for w in tree.dose.pi.WORLDS]
    metrics, logs = [], []
    for stage in ("fit","check"):
        for world in tree.dose.pi.WORLDS:
            day,member,routes,paths,off = stump.early.expanded_case(root,seed,stage,world)
            routes = routes[27:]
            rr = np.arange(len(day))
            dates = day.astype("datetime64[D]")
            blocked = np.unique(np.r_[dates,dates-1,dates+1])
            @lru_cache(maxsize=None)
            def train(date, parent, policy):
                return fit(histories,date,blocked,parent,policy)
            records = saved.query("stage==@stage and world==@world").set_index(["day","member"])
            phys = tree.past.physical(paths)
            neutral = tree.past.physical(off)
            loss = losses(phys[routes,rr].swapaxes(0,1)-neutral[:,None],neutral)
            keep = np.zeros(len(day),int)
            flip = keep.copy()
            supported = np.zeros(len(day),bool)
            sensor = supported.copy()
            constant = supported.copy()
            margins = np.zeros(len(day))
            for r,key in enumerate(zip(day,member)):
                if key not in records.index:
                    continue
                row = records.loc[key]
                raw = row[list(tree.FEATURES)].to_numpy(float)[None]
                old = tree.Rule(int(row.field),row.threshold,int(row.left),int(row.right))
                prog,high,x = directions(raw,int(row.parent),old)
                keep[r] = int(prog[0])
                assert keep[r] == row.program
                supported[r] = row.guard_delta != 0
                flip[r] = 8*(2-high[0])+keep[r]%8 if supported[r] else keep[r]
                if not supported[r]:
                    continue
                flat,gate,latest = train(dates[r], int(row.parent), old)
                constant[r] = flat.predict(x)[0]
                sensor[r] = gate.predict(x)[0]
                margins[r] = benefit(loss[r:r+1],high)[0]
                logs.append(dict(seed=seed,stage=stage,world=world,day=day[r],member=member[r],
                                 program=keep[r],alternative=flip[r],constant=constant[r],sensor=sensor[r],
                                 benefit=margins[r],latest=latest,field=gate.col,threshold=gate.threshold,
                                 left=gate.low,right=gate.high))
            prob = np.zeros(len(day))
            for date in np.unique(day[supported]):
                group = supported & (day==date)
                prob[group] = sensor[group].mean()
            key = dict(seed=seed,stage=stage,world=world)
            before = paths[routes[keep,rr],rr]
            after = paths[routes[flip,rr],rr]
            for method,choice in (("keep",np.zeros(len(day))),("constant",constant),("sensor",sensor),("shuffle",prob)):
                for end in (95,120,191):
                    original = tree.past.control.budget.physical(before[:,:end])
                    alternative = tree.past.control.budget.physical(after[:,:end])
                    observed = (original + choice[:,None]*(alternative-original)).mean(0)
                    base = tree.past.control.budget.physical(off[:,:end]).mean(0)
                    diff = observed-base
                    air = -100*diff[0]/base[0]
                    safe = (diff[1:] <= np.array([0.,0.,.05])+1e-9).all()
                    metrics.append(dict(**key,method=method,end=end,saving=air,water=safe,half=safe and air>=.5-1e-9,
                                        changes=choice.sum(),opportunities=supported.sum(),gain=choice@margins,
                                        **dict(zip(("air","nh","do","mean_nh"),diff))))
                    if method=="keep":
                        ref = reference.query("stage==@stage and world==@world and end==@end").iloc[0]
                        np.testing.assert_allclose(np.r_[air,diff],ref[["saving","air","nh","do","mean_nh"]].to_numpy(float),atol=1e-8,rtol=0)
            if pilot:
                return
    out = root/PROJECT/f"s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    for name,data in (("metrics",metrics),("decisions",logs)):
        pd.DataFrame(data).to_csv(out/f"{name}.csv",index=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions"):
            frames = [pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv",float_precision="round_trip") for s in range(10,15)]
            pd.concat(frames).to_csv(HERE/f"{name}.csv",index=False)
