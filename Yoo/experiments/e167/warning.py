"""Evaluate advance warnings of unique NH4 threshold entries in logged operation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e166"))
from online import e165, WEIGHT, corrections

OUT = e165.ROOT / "e167/main"
METHODS = ["slope", "logistic", "raw", "online", "static", "combined"]
STEPS = np.arange(1, 5)


def spread_correction(times, errors, spread, minutes):
    values = np.empty(len(times))
    num, den, cursor = 0., 1., 0
    delay = pd.Timedelta(minutes=minutes)
    for i, now in enumerate(times):
        while cursor < i and times[cursor] + delay <= now:
            num = (1 - WEIGHT) * num + WEIGHT * spread[cursor] * errors[cursor]
            den = (1 - WEIGHT) * den + WEIGHT * spread[cursor] ** 2
            cursor += 1
        values[i] = spread[i] * num / max(den, 1e-12)
    return values


def make_scores():
    frame, exo = e165.inputs()
    states = frame[e165.STATE].to_numpy(float)
    zones = frame[e165.ZONES].to_numpy(float)
    nh4 = states[:, 0]
    index = np.arange(len(frame))
    valid = index[(index % 96 >= 4) & (index % 96 < 92) & (nh4 <= 4)]
    history, i = valid[valid < 108*96], valid[valid >= 108*96]
    features = np.column_stack([nh4, nh4 - np.roll(nh4, 1)])
    logistic = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
    logistic.fit(features[history], (nh4[history[:, None] + STEPS] > 4).any(axis=1))
    times = frame.index[i]
    day = i // 96 - 108
    model = e165.Dynamics(e165.checked(108, "surrogate.pkl"))
    paths = e165.paths(model, states, exo, zones, i, False)[:, :, :, 0]
    mean, spread = paths.mean(axis=1), paths.std(axis=1)
    observed = nh4[i[:, None] + STEPS]
    offsets = (observed > 4).argmax(axis=1) + 1
    event = np.where((observed > 4).any(axis=1), i + offsets, -1)
    errors = observed - mean
    online = np.zeros_like(mean)
    static = np.zeros_like(mean)
    for h in range(4):
        mins = (h + 1) * 15
        online[:, h] = spread_correction(times, errors[:, h], spread[:, h], mins)
        fit = (times + pd.Timedelta(minutes=mins)) < frame.index[128*96]
        coef = np.dot(spread[fit,h],errors[fit,h]) / max(np.dot(spread[fit,h],spread[fit,h]),1e-12)
        static[:, h] = coef * spread[:, h]
    np.testing.assert_allclose(online[:,-1], corrections(times, errors[:,-1],spread[:,-1])[:,2])
    df = pd.DataFrame(dict(time=times, step=i, day=day, event=event,
                           slope=(nh4[i,None]+features[i,1,None]*STEPS).max(axis=1),
                           logistic=logistic.predict_proba(features[i])[:,1],
                           raw=mean.max(axis=1), online=(mean+online).max(axis=1),
                           static=(mean+static).max(axis=1)))
    percentiles = []
    for name in ["slope","online"]:
        ref = np.sort(df.loc[df.day < 20,name])
        percentiles.append(np.searchsorted(ref,df[name], side="right") / len(ref))
    df["combined"] = np.mean(percentiles,axis=0)
    return df


def alarms(steps, score, threshold):
    accepted = []
    next_step = -1
    for j in np.flatnonzero(score >= threshold):
        if steps[j] >= next_step:
            accepted.append(j)
            next_step = steps[j] + 4
    return np.array(accepted, dtype=int)


def choose(steps, event, score, budget):
    # Start at the least restrictive threshold; select on false alerts only.
    for threshold in np.unique(score):
        chosen = alarms(steps, score, threshold)
        if (event[chosen] < 0).sum() <= budget:
            return threshold
    return np.inf


def evaluate(ev, method, threshold, mode):
    steps, score, event = [ev[k].to_numpy() for k in ["step",method,"event"]]
    selected = alarms(steps, score, threshold)
    ids = event[selected]
    hits = set(ids[ids >= 0])
    eligible = set(event[event >= 0])
    lead = [(e - steps[selected[ids == e]].min()) * 15 for e in hits]
    raw = score >= threshold
    summary = dict(mode=mode, method=method, threshold=threshold, events=len(eligible),
                   detected=len(hits), false=int((ids < 0).sum()), alerts=len(ids),
                   precision=(ids>=0).mean() if len(ids) else np.nan,
                   window_tp=int((raw & (event>=0)).sum()), window_fp=int((raw & (event<0)).sum()),
                   median_lead_minutes=np.median(lead) if lead else np.nan)
    return summary, hits, [(mode,method,steps[j],event[j]) for j in selected]


def run():
    d = make_scores()
    cal, ev = d[d.day.between(20,39)], d[d.day>=40]
    assert len(ev)==3289 and len(set(ev.event)-{-1}) == 14
    rows, details, comparisons, per_event = [], [], [], []
    for mode, selection, budget in [("frozen",cal,10),("retrospective",ev,20)]:
        hits = {}
        for method in METHODS:
            threshold = choose(selection.step.to_numpy(),selection.event.to_numpy(),selection[method].to_numpy(),budget)
            row, hits[method], notifications = evaluate(ev,method,threshold,mode)
            rows.append(row)
            details.extend(notifications)
            for event in sorted(set(ev.event)-{-1}):
                per_event.append((mode,method,event,event in hits[method]))
        for cand in ["online","combined"]:
            for baseline in ["slope","logistic","static"]:
                w, l = len(hits[cand]-hits[baseline]), len(hits[baseline]-hits[cand])
                comparisons.append((mode,cand,baseline,w,l,binomtest(w,w+l).pvalue if w+l else 1.))
    OUT.mkdir(exist_ok=True,parents=True)
    d.to_csv(OUT/"scores.csv",index=False)
    report = pd.DataFrame(rows)
    report.to_csv(OUT/"metrics.csv",index=False)
    for data, cols, name in [(details,["mode","method","step","event"],"alerts"),
                             (per_event,["mode","method","event","detected"],"events"),
                             (comparisons,["mode","method","baseline","wins","losses","exact_p"],"paired")]:
        pd.DataFrame(data,columns=cols).to_csv(OUT/(name+".csv"),index=False)
    print(report.round(4).to_string(index=False))


def check():
    t = pd.date_range("2021-01-01",periods=15,freq="15min")
    truth = np.arange(1.,16.)
    spread = np.ones(15)
    for h in range(1,5):
        before = spread_correction(t,truth,spread,15*h)
        assert before[h] == .02
        altered = truth.copy()
        altered[6:] += 100
        np.testing.assert_array_equal(before[:6+h], spread_correction(t,altered,spread,15*h)[:6+h])
    np.testing.assert_array_equal(alarms(np.arange(9),np.ones(9),1),[0,4,8])


if __name__ == "__main__":
    check()
    if len(sys.argv)==1:
        run()
