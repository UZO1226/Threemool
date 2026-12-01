"""Fit information and capacity controls and compare acceptance at fixed calibration thresholds."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES = ["nh4","no3","do1","do2","do3","flow","temp","sin","cos","in_nh4","prev_air",
            "low","high","base_score"]
HISTORY = ["d15","d60"]


def make_curve(score, y, unsafe):
    decisions = pd.DataFrame(dict(threshold=score,accepted=1,miss=y,unsafe=unsafe))
    totals = decisions.groupby("threshold").sum().sort_index().cumsum()
    totals.loc[-np.inf] = 0
    return totals.sort_index()


def classify(df,seed):
    copies = df[HISTORY].copy()
    rng = np.random.default_rng(seed)
    for indices in df.groupby(["split","day"]).indices.values():
        copies.iloc[indices] = df.iloc[rng.permutation(indices)][HISTORY].to_numpy()
    for j,col in enumerate(HISTORY):
        df["perm_"+col] = copies.iloc[:,j]
    low = df[[f"low_nh{i}" for i in range(5)]].to_numpy()>0
    high = df[[f"high_nh{i}" for i in range(5)]].to_numpy()>0
    df["y"] = (low & ~high).any(axis=1)
    df["u"] = low.any(axis=1)
    fit = df.split.eq("fit")
    scores = {"existing":df.base_score.to_numpy()}
    for name,extra,leaves in [("current",[],7),("history",HISTORY,7),
                              ("permuted",["perm_d15","perm_d60"],7),("larger",[],15)]:
        features = df[FEATURES+extra]
        target = df.loc[fit,"y"]
        if target.nunique()==1:
            scores[name] = np.full(len(df),float(target.iloc[0]))
        else:
            model = HistGradientBoostingClassifier(max_iter=63,max_leaf_nodes=leaves,min_samples_leaf=20,
                        learning_rate=.08,early_stopping=False,random_state=190)
            model.fit(features[fit],target)
            scores[name] = model.predict_proba(features)[:,1]
    return scores


def evaluate(df,prefix,seed):
    scores = classify(df,seed)
    cal,dev = df.split.eq("cal"),df.split.eq("dev")
    assert df.loc[df.split.eq("fit"),"day"].max()<df.loc[cal,"day"].min()
    assert df.loc[cal,"day"].max()<df.loc[dev,"day"].min()
    stats, curves, predictions = [], [], []
    for name,score in scores.items():
        c = make_curve(score[cal],df.y[cal].to_numpy(),df.u[cal].to_numpy())
        threshold = c[c.miss<=df.y[cal].sum()*.05].index[-1]
        d = make_curve(score[dev],df.y[dev].to_numpy(),df.u[dev].to_numpy())
        selected = dev & (score<=threshold)
        fixed_miss = d[d.miss<=.05*df.y[dev].sum()].iloc[-1]
        fixed_count = d[d.accepted<=.5*dev.sum()].iloc[-1]
        stats.append(dict(prefix=prefix,seed=seed,model=name,threshold=threshold,n=dev.sum(),
                 events=df.y[dev].sum(),days=df.loc[dev & df.y,"day"].nunique(),
                 accepted=selected.sum(),miss=df.y[selected].sum(),unsafe=df.u[selected].sum(),
                 accepted_at_5pct=fixed_miss.accepted,accepted_at_half=fixed_count.accepted,
                 miss_at_half=fixed_count.miss))
        curves.append(d.reset_index().assign(prefix=prefix,seed=seed,model=name))
        predictions.append(df.loc[~df.split.eq("fit"),["split","day","step","y","u"]].assign(
            prefix=prefix,seed=seed,model=name,score=score[~df.split.eq("fit")]))
    return stats,curves,predictions


def main(raw,out):
    stats,curves,predictions = [],[],[]
    for prefix in (108,148):
        for seed in range(10,15):
            df=pd.read_csv(raw/f"p{prefix}_s{seed}.csv.gz")
            s,c,d=evaluate(df,prefix,seed)
            stats+=s
            curves+=c
            predictions+=d
    stats=pd.DataFrame(stats)
    stats.to_csv(out/"operating_points.csv",index=False)
    pd.concat(curves).to_csv(raw/"curves.csv.gz",index=False)
    pd.concat(predictions).to_csv(raw/"scores.csv.gz",index=False)
    for (prefix,seed),g in stats.groupby(["prefix","seed"]):
        g=g.set_index("model")
        h=g.loc["history"]
        leads=(h.accepted-g.accepted)/h.n
        primary=(leads[["current","existing"]]>=.02).all()
        controls=(leads[["permuted","larger"]]>0).all()
        count_gate=h.events>=30 and h.days>=10
        passes=count_gate and primary and controls and h.miss<=g.miss.min() and h.unsafe<=g.unsafe.min()
        print(prefix,seed,"n,events,days",h.n,h.events,h.days,"support",count_gate,"pass",passes)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.raw,a.out)
