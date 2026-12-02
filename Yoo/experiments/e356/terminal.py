"""Evaluate held-week terminal airflow estimates on new pulse shapes."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = ("original", "early", "late", "both")
METHODS = ("during", "day_tail", "total_tail")
WORLDS = ("raw", "refit")
HEADS = (95, 120)
AIR_MAX = 9000.


def design(delta, end):
    multiplier = (95 - np.asarray(end)) / 95
    return np.concatenate((delta, delta * multiplier[..., None]), axis=-1)


def history(root, seed):
    inputs, labels = [], []
    with np.load(root / "e292_calendar_coverage" / f"s{seed}" / "model_all_84.npz") as f:
        days = f["day"]
    assert len(days) == 84 and (np.diff(days.astype("datetime64[D]")) == np.timedelta64(1,"D")).all()
    for d, following in zip(days[:-1], days[1:]):
        features, targets = [], []
        for world in WORLDS:
            source = root / "e296_terminal_value" / f"s{seed}" / "history" / world / (d + ".npz")
            costs = root / "e326_joint_horizons" / f"s{seed}" / "training" / world / (d + ".npz")
            with np.load(source) as a, np.load(costs) as b:
                assert a["day"].item() == b["day"].item() == d and b["next_day"].item() == following
                for k in ("batch", "member"):
                    np.testing.assert_array_equal(a[k], b[k])
                states = a["terminal"].astype(float)
                observed = np.stack((states[...,0], states[...,2:5].max(axis=-1), states[...,-1]), axis=-1)
                # Training labels use positive savings. Convert both terminal states and labels to intervention minus neutral.
                difference = observed[:,:,1:] - observed[:,:,:1]
                during = a["during"]
                gain = b["cost"][:,:,1:,0].reshape(2,5,14,3)[:,:,::2]
                np.testing.assert_allclose(during + a["tail"], gain[0], atol=1e-8, rtol=0)
                target = during[...,None] - gain.transpose(1,2,3,0)
                np.testing.assert_allclose(target[...,0], -a["tail"], atol=1e-8, rtol=0)
            features.append(design(difference, np.arange(12,85,12)[None,:,None]).reshape(-1,6))
            targets.append(target.reshape(-1,2))
        inputs.append(np.concatenate(features))
        labels.append(np.concatenate(targets))
    return days, np.stack(inputs), np.stack(labels)


def regress(x, y):
    x = x.reshape(-1,6)
    y = y.reshape(-1,2)
    scale = np.sqrt((x*x).mean(axis=0))
    scale[scale == 0] = 1.
    z = x / scale
    penalty = .01 * len(x)
    beta = np.linalg.solve(z.T @ z + penalty * np.eye(6), z.T @ y)
    independent = np.linalg.lstsq(np.vstack((z, np.sqrt(penalty)*np.eye(6))),
                                  np.vstack((y, np.zeros((6,2)))), rcond=None)[0]
    np.testing.assert_allclose(beta, independent, rtol=1e-8, atol=1e-8)
    return beta / scale[:,None]


def fit_days(days, day, stage):
    use = np.ones(len(days)-1, dtype=bool)
    if stage == "fit":
        idx, = np.flatnonzero(days == day)
        assert idx % 7 == 0
        week = np.arange(len(days)) // 7 == idx // 7
        use = ~(week[:-1] | week[1:])
    else:
        assert day > days[-1]
    return use


def observations(root, seed, stage, world):
    cell = Path(f"s{seed}") / stage / world
    with np.load(root / "e325_overnight" / cell / "interleaved.npz") as f:
        day, member, code = [f[k] for k in ("day","member","code")]
        original = np.stack([f[k] for k in ("air","nh4","max_do")], axis=-1)
    paths = [original]
    for name in ARMS[1:]:
        with np.load(root / "e354_half_cuts" / cell / (name+".npz")) as f:
            for k,v in (("day",day),("member",member),("code",code)):
                np.testing.assert_array_equal(f[k],v)
            paths.append(f["trace"])
    return day, member, code, np.stack(paths)


def evaluate(root, seed):
    days, x, y = history(root, seed)
    models = {}
    rows = []
    for stage in ("fit", "check"):
        for world in WORLDS:
            day, member, code, paths = observations(root,seed,stage,world)
            for d in np.unique(day[code>0]):
                mask = day == d
                np.testing.assert_array_equal(member[mask], np.arange(5))
                assert len(np.unique(code[mask])) == 1
                begin = 6*((int(code[mask][0])-1)//3)
                end = begin + 12
                use = fit_days(days,d,stage)
                key = tuple(days[:-1][use])
                if key not in models:
                    models[key] = regress(x[use],y[use])
                data = paths[:,mask]
                state = data[:,:,end-1]
                terminal = np.stack((state[...,1],state[...,2],state[...,0]/AIR_MAX),axis=-1).astype(np.float32).astype(float)
                for i,j in combinations(range(len(ARMS)),2):
                    flow = .25 * (data[i,...,0] - data[j,...,0])
                    assert (flow[:,:begin] == 0).all()
                    during = flow[:,:end].sum(axis=1)
                    predicted = design(terminal[i]-terminal[j],end) @ models[key]
                    forecasts = np.stack((during,during+predicted[:,0],during+predicted[:,1]),axis=1)
                    identical = (data[i] == data[j]).all(axis=(1,2))
                    np.testing.assert_array_equal(forecasts[identical],0.)
                    for length in HEADS:
                        actual = flow[:,:length].sum(axis=1)
                        np.testing.assert_allclose(actual,during+flow[:,end:length].sum(axis=1),atol=1e-9,rtol=0)
                        for k, m in enumerate(member[mask]):
                            rows.append(dict(seed=seed,stage=stage,world=world,day=d,member=m,start=begin,
                                left=ARMS[i],right=ARMS[j],end=length,training_days=len(key),
                                identical=identical[k],actual=actual[k],**dict(zip(METHODS, forecasts[k]))))
    return rows


def run(root):
    folder = root / "e356_overnight_terminal"
    folder.mkdir(parents=True,exist_ok=True)
    details = pd.DataFrame([row for s in range(10,15) for row in evaluate(root,s)])
    details.to_csv(folder / "pairs.csv",index=False)
    cells = []
    for key,g in details.groupby(["seed","stage","world","end"]):
        counts = g.groupby("day").size()
        assert (counts == 30).all()
        diff = g.actual != 0
        for method in METHODS:
            err = (g[method] - g.actual).abs()
            cells.append(dict(zip(("seed","stage","world","end"),key),method=method,days=len(counts),
                              pairs=len(g),identical=int(g.identical.sum()),nonzero=int(diff.sum()),
                              mae=err.groupby(g.day).mean().mean(),
                              sign_correct=int((np.sign(g[method][diff])==np.sign(g.actual[diff])).sum())))
    scores = pd.DataFrame(cells)
    scores.to_csv(HERE / "errors.csv",index=False)
    compared = scores.pivot(index=["seed","stage","world","end"],columns="method",values="mae").reset_index()
    compared["better_than_both"]=(compared.total_tail<compared.during)&(compared.total_tail<compared.day_tail)
    compared.to_csv(HERE / "paired_mae.csv",index=False)
    total = compared.query("end == 120")
    print(total[["during","day_tail","total_tail"]].mean())
    print(total.better_than_both.sum(),total.groupby("seed").better_than_both.all().sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
