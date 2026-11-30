"""Paired operating points and interventions in the two DARROW development worlds."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/home/jio/fcsrl_src/results/e174/main")
ARMS = ("offset", "full", "frozen", "ppo")
WORLDS = ("v11", "past148")


def read(arm, seed, world, mode):
    with np.load(OUT / arm / f"seed_{seed}/{world}_{mode}.npz") as data:
        assert data["air"].shape == (200, 95)
        dates = pd.date_range("2021-10-01", periods=40).strftime("%Y-%m-%d")
        np.testing.assert_array_equal(data["day"], np.repeat(dates,5))
        np.testing.assert_array_equal(data["member"], np.tile(np.arange(5),40))
        nh4 = data["nh4"] > 4
        do = data["do"] > 2
        np.testing.assert_array_equal(nh4, data["v_nh4"])
        np.testing.assert_array_equal(do, data["v_do"])
        if mode == "off":
            assert not data["used"].any()
        a = data["air"].sum(axis=1)*.25
        n, d = nh4.sum(axis=1), do.sum(axis=1)
        tab = pd.DataFrame(dict(air=a, cost=n+d, nh4_minutes=15*n, do_minutes=15*d,
                                intervention_pct=data["used"].mean(axis=1)*100,
                                within_limit_pct=((n+d)<=12)*100), index=data["day"])
        return tab.groupby(level=0).mean()


def main():
    blocks = ((np.random.default_rng(0).integers(40,size=(2000,8,1))+np.arange(5))%40).reshape(2000,40)
    audits = []
    for arm in ARMS:
        for seed in range(8):
            folder = OUT / arm / f"seed_{seed}"
            run = pd.read_json(folder / "train_log.json")
            saved = json.loads((folder / "audit.json").read_text())
            assert len(run) == 66 and saved == {"steps": 401280, "arm": arm, "seed": seed, "reloaded": True}
            assert np.isfinite(run.to_numpy(dtype=float)).all()
            if arm in ("offset", "full"):
                assert (run.offset_rms > 0).any()
                audits.append(dict(arm=arm, seed=seed, last10_offset_rms=run.offset_rms.iloc[-10:].mean(),
                                   last10_trend_loss=run.trend_loss.iloc[-10:].mean()))
    pd.DataFrame(audits).to_csv(OUT/"training_diagnostics.csv", index=False)
    daily, pairs = [], []
    for seed in range(8):
        for world in WORLDS:
            for mode in ("off","on"):
                frames = {arm:read(arm,seed,world,mode) for arm in ARMS}
                for arm,frame in frames.items():
                    daily.append(frame.rename_axis("day").reset_index().assign(arm=arm,seed=seed,world=world,mode=mode))
                for arm,ref in combinations(ARMS,2):
                    delta = frames[arm]-frames[ref]
                    cost_counts = np.rint(5*delta.cost.to_numpy()).astype(int)
                    np.testing.assert_allclose(5*delta.cost.to_numpy(), cost_counts, atol=1e-9, rtol=0)
                    al,ah = np.quantile(delta.air.to_numpy()[blocks].mean(axis=1),[.025,.975])
                    cl,ch = np.quantile(cost_counts[blocks].sum(axis=1)/(40*5),[.025,.975])
                    pairs.append(dict(arm=arm, ref=ref, seed=seed, world=world, mode=mode,
                                      **delta.mean().to_dict(),air_low=al,air_high=ah,cost_low=cl,cost_high=ch,
                                      favorable=bool(ch<0 and al<=0), joint=bool(ch<0 and ah<=0)))
    day = pd.concat(daily,ignore_index=True)
    day.to_csv(OUT/"daily.csv",index=False)
    metrics = ["air","cost","nh4_minutes","do_minutes","intervention_pct","within_limit_pct"]
    ops = day.groupby(["world","mode","arm","seed"])[metrics].mean()
    ops.to_csv(OUT/"operating_points.csv")
    summary = ops.groupby(["world","mode","arm"]).mean()
    summary.to_csv(OUT/"summary.csv")
    pair = pd.DataFrame(pairs)
    pair.to_csv(OUT/"paired.csv",index=False)
    decisions = []
    for (arm,ref),g in pair.groupby(["arm","ref"]):
        unfiltered = g[g["mode"]=="off"]
        shield_air = g[g["mode"]=="on"].groupby("world").air.mean()
        favorable = unfiltered.pivot(index="seed",columns="world",values="favorable")
        joint = unfiltered.pivot(index="seed",columns="world",values="joint")
        n, n_joint = int(favorable.all(axis=1).sum()), int(joint.all(axis=1).sum())
        decisions.append(dict(arm=arm,ref=ref,paired_both_worlds=n,both_joint=n_joint,
                              favorable_v11=int(favorable.v11.sum()),favorable_prefix=int(favorable.past148.sum()),
                              air_brake_v11=shield_air.v11,air_brake_prefix=shield_air.past148,
                              passed=bool(n>=6 and (shield_air<=0).all())))
    decision = pd.DataFrame(decisions)
    decision.to_csv(OUT/"decision.csv",index=False)
    for ref in ("full","frozen"):
        row=decision.query("arm=='offset' and ref==@ref").iloc[0]
        print(ref,row.to_dict())
    print(summary.round(3))


if __name__=="__main__":
    main()
