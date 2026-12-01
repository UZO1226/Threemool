"""Fit e164's risk probes on the Uster operating record."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("yoo_e164", HERE.parent / "e164/pilot.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
ROOT = Path("/home/jio/fcsrl_src/results")
DATA = ROOT / "external-data-scout-20261201/Uster/Uster_MonitoringData.csv"
OUT = ROOT / "e179/main"
COLS = ["NH4", "DO", "inflow", "NH4_load", "temp", "level", "airflow"]


def windows(frame, reactor):
    v = frame[[f"{c}_SB{reactor}" for c in COLS]].to_numpy()
    nh, do, _, _, temp, level, air = v.T
    valid = np.isfinite(v).all(1) & (v >= 0).all(1) & (temp > 0) & (level > 0)
    spans = np.lib.stride_tricks.sliding_window_view(valid, 7)
    i = np.flatnonzero(spans.all(1)) + 3
    future = i[:, None] + np.arange(1, 4)
    features = np.column_stack((v, nh - np.roll(nh, 1), nh - np.roll(nh, 3)))
    cost = (nh > 4).astype(float) + (do > 2)
    return dict(x=features[i], future_x=features[i+1], normal=nh[i] <= 4,
                target=(nh[future] > 4).any(1), trend=nh[i]+3*(nh[i]-nh[i-1]),
                level=nh[i], a=air[i+1, None],
                feas=(cost[future]*.99**np.arange(3)).max(1),
                time=frame.index.to_numpy()[i], reactor=np.full(len(i), reactor))


def load():
    df = pd.read_csv(DATA, encoding="latin1")
    df.columns = [c.split(" [")[0] for c in df]
    df.index = pd.to_datetime(df.pop("Time"), format="%d-%m-%Y %H:%M:%S")
    assert df.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=20)).all()
    splits = []
    for start, stop in [("2018-04-01","2018-12-01"), ("2018-12-01","2019-02-01"),
                        ("2019-02-01","2019-06-01")]:
        frame = df.loc[(df.index >= start) & (df.index < stop)]
        parts = [windows(frame, r) for r in range(1, 7)]
        splits.append({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    train = splits[0]
    center, scale = train["x"].mean(0), train["x"].std(0)
    air_scale = np.quantile(train["a"], .99)
    assert (scale > 0).all() and air_scale > 0
    for data in splits:
        for key in ["x", "future_x"]:
            data[key] = (data[key] - center) / scale
        data["a"] = data["a"] / air_scale
    return splits


def check():
    t = pd.date_range("2018-04-01", periods=18, freq="20min")
    f = pd.DataFrame(1., index=t, columns=[f"{c}_SB1" for c in COLS])
    f.loc[t[9], "NH4_SB1"] = 5
    before = windows(f, 1)
    assert before["target"][3] and not before["target"][2]
    f.loc[t[7]:] += 9
    np.testing.assert_array_equal(before["x"][:4], windows(f, 1)["x"][:4])
    f.loc[t[7], "NH4_SB1"] = np.nan
    assert not np.isin(windows(f, 1)["time"], t[4:11]).any()
    assert before["time"].min() == t[3] and before["time"].max() == t[-4]
    assert pilot.cutoff(np.ones(100), np.zeros(100,bool)) == 1


def main():
    check()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    train, cal, ev = load()
    splits = [cal, ev]
    frames = [pd.DataFrame({k:d[k][d["normal"]] for k in
                            ("time","reactor","target","trend","level")}) for d in splits]
    for method in pilot.METHODS:
        for seed in range(3):
            preds = pilot.fit(method, seed, train, cal, ev)
            for df, pred in zip(frames, preds):
                df[f"{method}_{seed}"] = pred.astype(float)
        for df in frames:
            df[method] = df[[f"{method}_{s}" for s in range(3)]].mean(axis=1)
    for name, frame in zip(["cal", "eval"],frames):
        assert frame.notna().all().all() and not frame.duplicated(["time","reactor"]).any()
        frame.to_csv(OUT/f"{name}_scores.csv.gz", index=False)
    metrics, daily = [], {}
    c, e = frames
    dates = pd.date_range("2019-02-01", "2019-05-31")
    for m in [col for col in c if col not in ("time","reactor","target")]:
        for mode, data in [("frozen",c), ("matched_rank",e)]:
            th = pilot.cutoff(data[m].to_numpy(), data.target.to_numpy())
            alert = e[m] > th
            tp, fp = alert & e.target, alert & ~e.target
            metrics.append(dict(method=m, mode=mode, threshold=th,tp=tp.sum(),fp=fp.sum(),
                                fn=e.target.sum()-tp.sum(),tn=(~e.target).sum()-fp.sum()))
            if mode == "frozen":
                daily[m]=pd.DataFrame(dict(tp=tp,fp=fp)).groupby(e.time.dt.normalize()).sum().reindex(dates,fill_value=0).to_numpy()
    rng = np.random.default_rng(42)
    b = rng.integers(len(dates),size=(2000,18,1))
    b = ((b+np.arange(7))%len(dates)).reshape(2000,-1)[:,:len(dates)]
    intervals=[]
    for m in ["trend","mlp","supervised_encoder","random","level"]:
        delta=daily["real_repr"]-daily[m]
        ci=np.quantile(delta[b].sum(1), [.025,.975], axis=0)
        for j,key in enumerate(["tp","fp"]):
            intervals.append(dict(baseline=m, metric=key, delta=delta.sum(0)[j],
                                  low=ci[0,j],high=ci[1,j]))
    pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(intervals).to_csv(OUT/"intervals.csv",index=False)
    for name, d in zip(["train","cal","eval"],(train,cal,ev)):
        print(name, len(d["time"]),d["normal"].sum(),(d["target"] & d["normal"]).sum())
    print(pd.DataFrame(metrics).query("method in ['trend','real_repr','mlp','supervised_encoder']").to_string(index=False))


if __name__ == "__main__":
    main()
