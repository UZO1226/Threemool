"""Real-only representation pilot on the first 188 complete DARROW days."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from fcsrl.network.representation import Encoder
from fcsrl.network.utils import MLP

RAW = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv")
OUT = Path("/home/jio/fcsrl_src/results/e164/main")
METHODS = ("mlp", "random", "supervised_encoder", "real_repr")
SENSORS = ["NH4", "NO3", "DO_1", "DO_2", "DO_3", "Temp", "Q_inf"]
AIR = [f"Q_air_{i}" for i in range(1, 6)]


def examples(df):
    nh = df.NH4.to_numpy()
    hours = df.index.hour + df.index.minute / 60
    phase = 2 * np.pi * hours / 24
    air = df[AIR].sum(axis=1).to_numpy()
    feat = np.column_stack([df[SENSORS], np.sin(phase), np.cos(phase), np.roll(air, 1),
                            nh - np.roll(nh, 1), nh - np.roll(nh, 4)])
    i = np.arange(4, len(df)-4)
    cost = (nh > 4).astype(float) + (df[SENSORS[2:5]].max(axis=1).to_numpy() > 2)
    future = i[:, None] + np.arange(1, 5)
    return dict(x=feat[i], future_x=feat[i+1], a=air[i, None]/4500-1,
                feas=np.max(cost[future] * .99**np.arange(4), axis=1),
                normal=nh[i] <= 4, target=nh[i+1] > 4, trend=2*nh[i]-nh[i-1],
                time=df.index[i].to_numpy())


def load(path):
    start = pd.read_csv(path, sep="\t", nrows=1, usecols=["DATETIME"]).iloc[0, 0]
    first = pd.Timestamp(start)
    stop = pd.Timestamp("2021-11-10") + pd.Timedelta(minutes=first.minute % 15)
    steps = int((stop-first) / pd.Timedelta(minutes=15))
    df = pd.read_csv(path, sep="\t", nrows=steps, parse_dates=["DATETIME"]).set_index("DATETIME")
    df = df.loc["2021-05-06":]
    assert len(df) == 188*96 and df.index[-1].date().isoformat() == "2021-11-09"
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(minutes=15)).all()
    assert np.isfinite(df[SENSORS+AIR]).all().all()
    parts = [examples(day) for _, day in df.groupby(df.index.date)]
    def combine(days):
        return {k: np.concatenate([d[k] for d in days]) for k in days[0]}
    return combine(parts[:112]), combine(parts[112:148]), combine(parts[148:])


def cutoff(score, target):
    neg = np.sort(score[~target])[::-1]
    return neg[len(neg)//100]  # Strictly greater scores pass. Ties stay together.


class Probe(nn.Module):
    def __init__(self, method, width):
        super().__init__()
        self.method = method
        self.enc = Encoder(width, 1, 32, 32, [64, 64])
        self.head = nn.Linear(32, 1)
        if method == "mlp":
            self.plain = MLP(width, [64, 64], 1)
        if method == "random":
            self.enc.requires_grad_(False)
        if method == "real_repr":
            self.fixed = deepcopy(self.enc).requires_grad_(False)
            self.proj = MLP(32, [64, 64], 16)
            self.post = nn.Linear(16, 16, bias=False)
            self.feas = nn.Linear(32, 1)

    def forward(self, x):
        if self.method == "mlp":
            return self.plain(x).flatten()
        return self.head(self.enc.zs(x)).flatten()


def fit(method, seed, train, cal, ev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Probe(method, train["x"].shape[1])
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=.001)
    x, nx, a, y, feas = [torch.tensor(train[k], dtype=torch.float32)
                         for k in ("x", "future_x", "a", "target", "feas")]
    normal = torch.from_numpy(train["normal"])
    weight = (1-y[normal]).sum()/y[normal].sum()
    for _ in range(500):
        ids = rng.integers(len(x), size=256)
        mask = normal[ids]
        if method == "real_repr":
            zs = model.enc.zs(x[ids])
            logits = model.head(zs).flatten()
            pred = model.enc.zsa(zs, a[ids])
            with torch.no_grad():
                target = model.proj(model.fixed.zs(nx[ids]))
            aux = -0.5*F.cosine_similarity(model.post(model.proj(pred)), target).mean()
            aux = aux + F.mse_loss(model.feas(pred).flatten(), feas[ids])
        else:
            logits = model(x[ids])
            aux = 0
        loss = F.binary_cross_entropy_with_logits(logits[mask], y[ids][mask], pos_weight=weight) + aux
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if method == "real_repr":
            with torch.no_grad():
                for fixed, live in zip(model.fixed.parameters(), model.enc.parameters()):
                    fixed.lerp_(live, .01)
    with torch.no_grad():
        return [model(torch.as_tensor(d["x"][d["normal"]], dtype=torch.float32)).sigmoid().numpy()
                for d in (cal, ev)]


def check():
    t = pd.date_range("2021-05-06 00:12", periods=96, freq="15min")
    day = pd.DataFrame(0., index=t, columns=SENSORS+AIR)
    day.loc[t[12], "NH4"] = 4
    day.loc[t[13], ["NH4", "DO_1"]] = [5, 3]
    d = examples(day)
    i = np.flatnonzero(d["time"] == t[12])[0]
    assert d["target"][i] and d["normal"][i] and d["feas"][i] == 2 and not d["normal"][i+1]
    day.loc[t[13]:, SENSORS+AIR] += 100
    np.testing.assert_array_equal(d["x"][:i+1], examples(day)["x"][:i+1])
    assert cutoff(np.arange(200), np.zeros(200, bool)) == 197
    assert cutoff(np.ones(100), np.zeros(100, bool)) == 1


def run(path, out):
    train, cal, ev = load(path)
    mean, sd = train["x"].mean(axis=0), train["x"].std(axis=0)
    assert (sd > 0).all()
    for split in (train, cal, ev):
        for key in ("x", "future_x"):
            split[key] = (split[key] - mean)/sd
    labels = [d["target"][d["normal"]] for d in (cal, ev)]
    days = pd.to_datetime(ev["time"][ev["normal"]]).normalize()
    day_ids, dates = pd.factorize(days)
    assert len(dates) == 40
    scores = {"trend": [d["trend"][d["normal"]] for d in (cal, ev)]}
    for m in METHODS:
        sets = [fit(m, seed, train, cal, ev) for seed in range(3)]
        scores[m] = [np.mean(vectors, axis=0) for vectors in zip(*sets)]
        for seed, pair in enumerate(sets):
            scores[f"{m}_s{seed}"] = pair
    rows, counts = [], {}
    for m, (c, e) in scores.items():
        assert np.isfinite(c).all() and np.isfinite(e).all()
        for kind, th in [("frozen", cutoff(c, labels[0])), ("matched_rank", cutoff(e, labels[1]))]:
            alert = e > th
            day = np.stack([np.bincount(day_ids, weights=alert & event, minlength=40)
                            for event in (labels[1], ~labels[1])], axis=1)
            tp, fp = day.sum(axis=0).astype(int)
            rows.append(dict(method=m, mode=kind, threshold=th, tp=tp, fp=fp,
                             fn=int(labels[1].sum())-tp, tn=int((~labels[1]).sum())-fp,
                             calibration_fp=int(((c>th) & ~labels[0]).sum())))
            if kind=="frozen":
                counts[m] = day
    blocks = np.random.default_rng(0).integers(40,size=(10000,8,1))
    blocks = ((blocks + np.arange(5)) % 40).reshape(-1,40)
    comparisons = []
    for m in ("trend", "mlp", "supervised_encoder", "random"):
        diff = counts["real_repr"] - counts[m]
        ci = np.quantile(diff[blocks].sum(axis=1), [.025, .975], axis=0)
        for j, metric in enumerate(["tp","fp"]):
            comparisons.append(dict(baseline=m, metric=metric, difference=diff[:,j].sum(),
                                    low=ci[0,j], high=ci[1,j]))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"results.csv",index=False)
    pd.DataFrame(comparisons).to_csv(out/"intervals.csv",index=False)
    for name, d, j in [("cal",cal,0),("eval",ev,1)]:
        pd.DataFrame(dict(time=d["time"][d["normal"]],event=labels[j],
                          **{m:s[j].astype(np.float64) for m,s in scores.items()})).to_csv(out/f"{name}_scores.csv",index=False)
    print([(len(d["time"]), int(d["normal"].sum()), int((d["target"] & d["normal"]).sum()))
           for d in (train,cal,ev)])
    print(pd.DataFrame(rows).query("method in @METHODS or method == 'trend'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=["check","run"])
    parser.add_argument("--raw",type=Path, default=RAW)
    parser.add_argument("--out",type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check()
    if args.task == "run":
        run(args.raw,args.out)
