"""Fit second-stage action contrasts and score complete paired trajectories."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e715"))
from second_pulse import KEYS, OUTCOMES, PRE, POST, ROOT_PROJECT, guard, pi, run_part


def load(root, part):
    return pd.concat([pd.read_csv(root/ROOT_PROJECT/f"s{s}"/f"{part}.csv") for s in range(10,15)],
                     ignore_index=True)


def fit(train, names):
    rules = []
    for world in ("raw","refit"):
        g = train[(train.world == world) & train.possible & (train.end==120)]
        weights = 1/g.groupby("day").member.transform("size")
        weights /= weights.mean()
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
        model.fit(g[names].to_numpy(), g.extra_delta_air, standardscaler__sample_weight=weights,
                  ridge__sample_weight=weights)
        rules.append(model)
    return rules


def select(x, rules):
    return np.maximum.reduce([r.predict(x) for r in rules]) < 0


def evaluate(data, models, period):
    data = data.copy().reset_index(drop=True)
    u = data.possible
    mask = {}
    for mode, names in [("pre",PRE),("post",PRE+POST)]:
        mask[mode] = np.zeros(len(data),bool)
        mask[mode][u] = select(data.loc[u,names].to_numpy(),models[mode])
    mask["fixed"] = u & (data.nh4_change15 <= 0) & (data.request_change15 <= 0)
    groups = [data[k] for k in ["seed","world","day","end"]]
    rate = pd.Series(mask["post"]).groupby(groups).transform("sum") / u.groupby(groups).transform("sum").clip(lower=1)
    mask["random"] = u*rate
    np.testing.assert_allclose(mask["random"].groupby(groups).sum(), pd.Series(mask["post"]).groupby(groups).sum())
    mask["two"] = u
    mask["one"] = np.zeros(len(data),bool)
    mask["base"] = np.zeros(len(data),bool)
    good = u & (data.extra_delta_air < 0) & (data.extra_nh <= 0) & (data.extra_do <= 0) & (data.extra_mean_nh <= .05)
    mask["hindsight"] = good.groupby([data[k] for k in KEYS if k!="end"]).transform("all")
    scores = []
    for mode, take in mask.items():
        outcome = data[KEYS + ["baseline_air"]].copy()
        outcome["first_count"] = data.t.ge(0) & (mode != "base")
        outcome["feasible"] = u
        outcome["taken"] = take
        for key in OUTCOMES:
            outcome[key] = (data["single_"+key] + data["extra_"+key]*take) if mode!="base" else 0.
            outcome["vs_one_"+key] = outcome[key] - data["single_"+key]
        agg = outcome.groupby(["seed","world","end"])
        avg = agg[OUTCOMES+["vs_one_"+k for k in OUTCOMES]+["baseline_air"]].mean()
        avg["saving"] = -100*avg.delta_air/avg.baseline_air
        one_total = avg.baseline_air + avg.delta_air - avg.vs_one_delta_air
        avg["saving_vs_one"] = -100*avg.vs_one_delta_air/one_total
        avg["passed"] = ((avg.saving >= .5-1e-9) & (avg.nh <= 1e-9) & (avg["do"] <= 1e-9)
                         & (avg.mean_nh <= .05+1e-9))
        scores.append(avg.join(agg[["first_count","taken","feasible"]].sum()).assign(
            period=period, mode=mode).reset_index())
    actions = data.loc[data.end==120,KEYS+["t","possible"]].copy()
    for k in ("pre","post","fixed"):
        actions[k] = np.asarray(mask[k])[data.end==120]
    return pd.concat(scores,ignore_index=True), actions


def main(root):
    early, late = load(root,"early"), load(root,"late")
    dates = sorted(early.day.unique())
    assert len(dates)==40 and late.day.nunique()==39 and dates[-1]<late.day.min()
    assert pd.Timestamp(dates[18])+pd.Timedelta(days=1,hours=6,minutes=12)<pd.Timestamp(dates[20])
    train = early[early.day.isin(dates[:19])]
    models = {m:fit(train, names) for m,names in [("pre",PRE),("post",PRE+POST)]}
    joblib.dump(models,root/ROOT_PROJECT/"models.joblib")
    params = []
    for mode, rules in models.items():
        names = PRE if mode == "pre" else PRE + POST
        for world, rule in zip(("raw", "refit"), rules):
            scaler, ridge = rule.steps[0][1], rule.steps[1][1]
            params.extend(dict(mode=mode, world=world, feature=name, center=center, scale=scale,
                               weight=weight, intercept=ridge.intercept_)
                          for name, center, scale, weight in zip(names, scaler.mean_, scaler.scale_, ridge.coef_))
    pd.DataFrame(params).to_csv(HERE/"coefficients.csv",index=False)
    groups, actions = [], []
    for period, data in [("sep",early[early.day.isin(dates[20:])]),("oct_nov",late)]:
        group, flags = evaluate(data,models,period)
        groups.append(group)
        actions.append(flags)
    result = pd.concat(groups,ignore_index=True)
    for folder, modes in [(HERE.parent/"e715",["base","one","two","hindsight"]),
                          (HERE,["pre","post","fixed","random"])]:
        sub = result[result["mode"].isin(modes)]
        sub.to_csv(folder/"metrics.csv",index=False)
        sub.groupby(["seed","mode"]).passed.all().unstack().to_csv(folder/"by_seed.csv")
    pd.concat(actions,ignore_index=True).to_csv(HERE/"actions.csv",index=False)
    print(result[result.end==120].groupby(["period","mode","world"])[["saving","saving_vs_one","nh","do","taken"]].mean().round(3))


def verify(root, seed):
    study = pi.HistoricalStudy(seed,root/ROOT_PROJECT)
    bank,_ = guard.alarms()
    rules = joblib.load(root/ROOT_PROJECT/"models.joblib")["post"]
    all_saved = pd.read_csv(root/"e711_paired_state_effect"/f"s{seed}/late.csv")
    expected = pd.read_csv(HERE/"actions.csv").query("seed==@seed")
    full = pd.read_csv(study.out/"late.csv")
    dates = list(study.dates["late"][:-1])
    checks = []
    for world in ("raw","refit"):
        live = run_part(study,dates,world,bank,all_saved,False,lambda x:select(x,rules))
        keys = [k for k in KEYS if k!="end"]
        live = live.merge(expected[keys+["post"]],on=keys,validate="many_to_one")
        np.testing.assert_array_equal(live.applied,live.post)
        paired = full.set_index(KEYS).loc[pd.MultiIndex.from_frame(live[KEYS])]
        for key in OUTCOMES:
            val = (paired["single_"+key] + paired["extra_"+key]*live.post.to_numpy()).to_numpy()
            err = np.max(abs(live[key].to_numpy()-val))
            np.testing.assert_allclose(err,0,rtol=0,atol=1e-7)
            checks.append(dict(seed=seed,world=world,metric=key,second_actions=int(live.post.sum()//2),max_error=err))
    pd.DataFrame(checks).to_csv(HERE/f"live_check_s{seed}.csv",index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--verify-seed",type=int,choices=range(10,15))
    args = cli.parse_args()
    if args.verify_seed is None:
        main(args.root)
    else:
        verify(args.root,args.verify_seed)
