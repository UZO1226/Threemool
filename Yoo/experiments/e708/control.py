"""Compare threshold-crossing alarms under a common guarded reduction proposal."""
import argparse
from collections import deque
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e698"))
from online import pi
from verify_training import endpoints

MODES = ("base", "ungated", "level", "history")
PROJECT = "e708_real_history_guard"


def alarms():
    data = pd.read_csv(HERE.parent / "e707/predictions.csv")
    training = data.stage.eq("train")
    scores = pd.read_csv(HERE.parent / "e707/summary.csv").query("stage=='train'").set_index("model")
    bank = {}
    for name, features in [("level", ["nh4"]), ("history", ["nh4", "change"])]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        model.fit(data.loc[training, features].to_numpy(), data.loc[training, "cross"])
        probability = model.predict_proba(data[features].to_numpy())[:, 1]
        np.testing.assert_allclose(probability, data[name], atol=1e-12, rtol=0)
        bank[name] = model, scores.loc[name, "threshold"]
    return bank, data.loc[training, "day"].max()


@torch.no_grad()
def simulate(study, world, dates, bank, first_only_log=None, before_apply=None, accept_first=None, followup=None):
    env = study.envs[world]
    episodes = list(pi.old.all_episodes(dates, 5))
    n = len(episodes)
    modes = MODES if first_only_log is None else ("base", "history")
    env.reset(episodes * len(modes))
    mode = np.repeat(modes, n)
    guard = pi.recovery_brake(study.forecast)
    hist = deque(maxlen=5)
    traces, decisions = [], []
    diverged = np.zeros(len(mode), bool)
    considered = np.zeros(len(mode), bool)
    for t in range(120):
        if t == 95:
            env = pi.continue_env(env, study.days)
        obs = env.obs()
        hist.append(obs[:, 0].astype(float))
        actor = study.agent.act_det(obs)[:, 0]
        # Identical paths share the baseline actor output until their first actual intervention.
        linked = ~diverged
        base_index = np.arange(len(mode)) % n
        np.testing.assert_array_equal(obs[linked], obs[base_index[linked]])
        actor[linked] = actor[base_index[linked]]
        cmd, _ = guard(obs, actor, env)
        initial = pi.old.action_to_air(cmd)
        changed = np.zeros(len(mode), bool)
        eligible = changed.copy()
        if 4 <= t <= 88 and t % 4 == 0:
            now = hist[-1]
            eligible = (now >= 2) & (now <= 4)
            take = eligible & (mode != "base")
            if first_only_log is not None:
                take &= ~diverged
            if accept_first is not None:
                take &= ~considered
            for name, inputs in [("level", now[:, None]), ("history", np.column_stack((now, now-hist[0])))]:
                model, threshold = bank[name]
                take &= (mode != name) | (model.predict_proba(inputs)[:, 1] < threshold)
            if take.any():
                supply = pi.old.action_to_air(actor)
                want = np.maximum(supply[take] - 450, 0)
                request = actor.copy()
                request[take] = pi.request_for(want, supply[take], actor.dtype)
                safe, _ = guard(obs, request, env)
                reduction = initial - pi.old.action_to_air(safe)
                changed = take & (reduction > 0) & (reduction <= 450)
                if accept_first is not None and changed.any():
                    considered |= changed
                    accepted = accept_first(t, changed, obs, now-hist[0], initial, reduction)
                    changed[changed] = accepted
                if before_apply is not None and changed.any():
                    before_apply(t, changed, obs, now-hist[0], initial, reduction)
                cmd[changed] = safe[changed]
        if followup is not None:
            changed |= followup(t, obs, actor, cmd, initial, changed, guard, env)
        _, _, _, _, info = env.step(cmd)
        np.testing.assert_array_equal(info["air"] != initial, changed)
        if first_only_log is not None:
            first_only_log.append((initial - info["air"]) / 4)
        diverged |= changed
        traces.append(np.column_stack((info["air"], env.state[:, 0], env.state[:, 2:].max(axis=1))))
        decisions.append(np.column_stack((eligible, changed)))
    traces = np.stack(traces, axis=1).reshape(len(modes), n, 120, 3)
    decisions = np.stack(decisions, axis=1).reshape(len(modes), n, 120, 2)
    assert not decisions[:, :, 95:, 1].any()
    for trace, decision in zip(traces, decisions):
        before = ~np.maximum.accumulate(decision[:, :, 1], axis=1)
        np.testing.assert_array_equal(trace[before], traces[0][before])
    return episodes, traces, decisions


def run(root, seed, smoke):
    study = pi.HistoricalStudy(seed, root / PROJECT)
    dates = list(study.dates["early"])
    assert len(dates) == 40 and dates == sorted(dates)
    bank, last_train = alarms()
    assert dates[0] > last_train
    if smoke:
        dates = dates[:1]
    rows = []
    for world in ("raw", "refit"):
        episodes, traces, decisions = simulate(study, world, dates, bank)
        for mode, trace, decision in zip(MODES, traces, decisions):
            ep = endpoints(trace)
            for i, (day, member) in enumerate(episodes):
                for k, end in enumerate((95, 120)):
                    air, nh, do, mean_nh = ep[i, k]
                    rows.append(dict(seed=seed, world=world, half="first" if day in dates[:20] else "last",
                                     day=day, member=member, mode=mode, end=end, air=air, nh=nh, do=do,
                                     mean_nh=mean_nh, eligible=decision[i, :, 0].sum(), changed=decision[i, :, 1].sum()))
        print(seed, world, "actions per mode", decisions[:, :, :, 1].sum(axis=(1, 2)), flush=True)
    if not smoke:
        frame = pd.DataFrame(rows)
        out = study.out / "endpoints.csv"
        tmp = out.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(out)


def report(root):
    f = pd.concat([pd.read_csv(root / PROJECT / f"s{s}/endpoints.csv") for s in range(10, 15)])
    keys = ["seed", "world", "half", "end"]
    assert (f.groupby(keys + ["mode"]).size() == 100).all()
    measures = ["air", "nh", "do", "mean_nh"]
    means = f.groupby(keys + ["mode"])[measures].mean().reset_index()
    base = means.query("mode=='base'").drop(columns="mode")
    scored = means.merge(base, on=keys, suffixes=("", "_base"))
    scored["saving"] = 100 * (1 - scored.air / scored.air_base)
    for key in measures[1:]:
        scored[key] -= scored[key + "_base"]
    scored["passed"] = (scored.saving >= .5-1e-9) & (scored.nh <= 1e-9) & (scored["do"] <= 1e-9) & (scored.mean_nh <= .05+1e-9)
    paired = f.pivot(index=keys + ["day", "member"], columns="mode", values=measures + ["changed"])
    comparison = paired.xs("history", level="mode", axis=1) - paired.xs("level", level="mode", axis=1)
    comparison.groupby(keys).mean().to_csv(HERE.parent / "e709/history_minus_level.csv")
    for folder, modes in [(HERE, ["ungated", "level"]), (HERE.parent / "e709", ["history"])]:
        sub = scored[scored["mode"].isin(modes)]
        sub.to_csv(folder / "metrics.csv", index=False)
        flags = sub.groupby(["seed", "mode"]).passed.all().reset_index()
        flags.to_csv(folder / "by_seed.csv", index=False)
        counts = f[f["mode"].isin(modes) & (f.end == 120)].groupby(["mode","half","world"])[["eligible","changed"]].sum()
        counts.to_csv(folder / "usage.csv")
        print(flags.groupby("mode").passed.sum())
        print(sub[sub.end==120].groupby(["mode","half","world"])[["saving","nh","do"]].mean().round(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, choices=range(10, 15))
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.seed is None:
        report(args.root)
    else:
        run(args.root, args.seed, args.smoke)
