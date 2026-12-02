"""Use the two observed probe transitions to choose a learned plant response policy."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e420"))
import contrast

prior = contrast.prior
spec = importlib.util.spec_from_file_location("physical_controller", HERE.parent / "e420" / "controller.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
sys.path.insert(0, str(HERE.parent / "e396"))
import exceptions

PROJECT = "e423_probe_identifier"
WORLDS = ("raw", "refit")
METHODS = ("history", "before", "label", "opposite", "raw_only", "refit_only", "matched_random", "pooled")


def features(before, first, second):
    # Concentrations are measured at sensor precision, and air is integrated over 15 minutes.
    initial, step1, step2 = [x[:, 1:].astype(np.float32).astype(float) for x in (before, first, second)]
    return np.column_stack((initial, step1-initial, step2-step1, .25*first[:, 0], .25*second[:, 0]))


def observed(case):
    x = np.zeros((len(case.day), 8))
    rows = np.flatnonzero(case.code)
    start = 12 + 6*((case.code[rows]-1)//3)
    trace = case.paths[0]
    x[rows] = features(trace[rows, start-1], trace[rows, start], trace[rows, start+1])
    for k in (0, 1, -1):
        np.testing.assert_array_equal(case.paths[:, rows, start+k], np.broadcast_to(trace[rows, start+k], (16,len(rows),3)))
    return x


def identifier(cases, observed_by_world, keep, width):
    inputs = []
    labels = []
    for label, world in enumerate(WORLDS):
        valid = keep & (cases[world].code > 0)
        part = observed_by_world[world][valid, :width]
        inputs.append(part)
        labels.append(np.full(len(part), label))
    x, y = np.concatenate(inputs), np.concatenate(labels)
    if not len(x):
        return np.zeros(width), np.ones(width), np.zeros(width), 0.
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.
    fit = LogisticRegression(C=1/(len(x)*.001), solver="lbfgs", max_iter=2000, tol=1e-10)
    fit.fit((x-center)/scale, y)
    assert fit.n_iter_[0] < fit.max_iter
    return center, scale, fit.coef_[0], float(fit.intercept_[0])


def probability(model, x):
    center, scale, weight, bias = model
    return expit(np.sum((x[:, :len(weight)]-center)/scale*weight, axis=1)+bias)


def test():
    from types import SimpleNamespace
    a = np.zeros((2, 3))
    b = np.array([[4, 1, 2], [8, 3, 4]])
    c = 2*b
    np.testing.assert_array_equal(features(a, b, c)[0], [0, 0, 1, 2, 1, 2, 1, 2])
    cases = {w:SimpleNamespace(code=np.ones(6)) for w in WORLDS}
    samples = {w:np.full((6, 8), i) for i,w in enumerate(WORLDS)}
    keep = np.ones(6, bool)
    model = identifier(cases, samples, keep, 8)
    assert (probability(model, samples["raw"]) < .5).all() and (probability(model, samples["refit"]) > .5).all()
    assert not (probability(identifier(cases, samples, ~keep, 8), samples["raw"]) > .5).any()


def run(root, seed, smoke):
    fit = {w:prior.load(root, seed, "fit", w) for w in WORLDS}
    train_x = {w:observed(c) for w,c in fit.items()}
    train_days = fit["raw"].day
    old = root / controller.PROJECT / f"s{seed}"
    original = pd.read_csv(old/"rules.csv").query('method=="water_air"').set_index(["stage","fold"])
    study = prior.pi.HistoricalStudy(seed, root / PROJECT)
    initial_hash = prior.gate.hashes(study.checkpoint)
    metrics, decisions, bounds, calibration = [], [], [], []
    for stage in ("fit", "check"):
        cases = fit if stage == "fit" else {w:prior.load(root, seed, stage, w) for w in WORLDS}
        x = {w:observed(c) for w,c in cases.items()}
        days = cases["raw"].day
        np.testing.assert_array_equal(days, cases["refit"].day)
        weeks = pd.DatetimeIndex(days).to_period("W").astype(str).to_numpy()
        fold_ids = np.full(len(days), -1)
        experts, classifiers = [], []
        base_masks = {w:np.full(len(days), -1) for w in WORLDS}
        masks = {w:np.full((2, len(days)), -1) for w in WORLDS}
        probs = {w:np.full((2, len(days)), np.nan) for w in WORLDS}
        for fold in (np.unique(weeks) if stage == "fit" else ["all"]):
            rows = np.flatnonzero(weeks == fold if stage == "fit" else np.ones(len(days), bool))
            keep = prior.policy.eligible(train_days, days[rows], stage == "fit")
            pooled = contrast.fit(fit, keep, True)
            assert json.loads(json.dumps(controller.snapshot(pooled))) == json.loads(original.loc[(stage,fold),"model"])
            pair = [contrast.fit(fit, keep, True, response_world=w) for w in WORLDS]
            for expert in pair:
                assert (expert.prices is None) == (pooled.prices is None)
                if expert.prices is not None:
                    np.testing.assert_array_equal(expert.prices.physical_weights, pooled.prices.physical_weights)
            ids = [identifier(fit, train_x, keep, width) for width in (8, 2)]
            fold_ids[rows] = len(classifiers)
            experts.extend(pair)
            classifiers.append(ids[0])
            calibration.append(dict(seed=seed, stage=stage, fold=fold, active_days=len(set(train_days[keep & (fit["raw"].code>0)])),
                                    raw=json.dumps(controller.snapshot(pair[0])), refit=json.dumps(controller.snapshot(pair[1])),
                                    routers=json.dumps([[np.asarray(v).tolist() for v in m] for m in ids])))
            for w,c in cases.items():
                base_masks[w][rows] = contrast.route(pooled, c, rows)
                for idx in range(2):
                    masks[w][idx,rows] = contrast.route(pair[idx], c, rows)
                    probs[w][idx,rows] = probability(ids[idx], x[w][rows])
        assert (fold_ids >= 0).all()
        for label, (w,c) in enumerate(cases.items()):
            rows = np.arange(len(days))
            active = c.code > 0
            chosen = (probs[w] > .5).astype(int)
            chosen[:,~active] = 0
            assigned = 2*fold_ids.copy()
            def on_start(t, opening, log):
                assert len(log) == t
                live = features(log[-3][opening], log[-2][opening], log[-1][opening])
                np.testing.assert_array_equal(live, x[w][opening])
                ids = fold_ids[opening]
                selected = np.zeros(len(ids), int)
                for i in np.unique(ids):
                    ix = ids == i
                    p = probability(classifiers[i], live[ix])
                    np.testing.assert_array_equal(p, probs[w][0,opening[ix]])
                    selected[ix] = p > .5
                return 2*ids+selected
            trace, path = controller.replay(study, stage, w, c, experts, assigned, on_start=on_start)
            np.testing.assert_array_equal(assigned, 2*fold_ids+chosen[0])
            np.testing.assert_array_equal(path, masks[w][chosen[0], rows])
            with np.load(old/f"{stage}_{w}_water_air.npz") as ref:
                np.testing.assert_array_equal(ref["mask"], base_masks[w])
            if smoke:
                print(seed, "verified fitted controllers, online routing, physical replay and pooled control", flush=True)
                return
            prior.pi.publish(study.out/f"{stage}_{w}.npz", day=days, member=c.member, code=c.code, mask=path, trace=trace,
                             expert=chosen[0], alternatives=masks[w])
            p = contrast.physical(c.paths[masks[w],rows])
            baseline = contrast.physical(c.neutral).mean(axis=0)
            frequency = np.zeros(len(rows))
            for d in np.unique(days[active]):
                same = (days == d) & active
                frequency[same] = chosen[0,same].mean()
            values = {
                "history":p[chosen[0],rows], "before":p[chosen[1],rows],
                "raw_only":p[0], "refit_only":p[1], "label":p[label], "opposite":p[1-label],
                "matched_random":p[0]+frequency[:,None,None]*(p[1]-p[0]),
                "pooled":contrast.physical(c.paths[base_masks[w],rows]),
            }
            costs = prior.capacity.contributions(c.paths[masks[w],rows], c.neutral)
            pick = exceptions.minimum(costs)
            bounds.append(dict(seed=seed, stage=stage, world=w, feasible=pick is not None))
            if pick is not None:
                values["future_choice"] = p[pick,rows]
            for method, v in values.items():
                for j,end in enumerate(prior.capacity.ENDS):
                    delta = v.mean(axis=0)[j] - baseline[j]
                    saving = -100*delta[0]/baseline[j,0]
                    safe = bool((delta[1:] <= prior.capacity.LIMIT[1:]+1e-9).all())
                    half = safe and saving >= .5-1e-9
                    if method == "future_choice":
                        assert half
                    metrics.append(dict(seed=seed,stage=stage,world=w,method=method,end=end,saving_pct=saving,
                                        safe=safe,half=half,**dict(zip(prior.capacity.report.MEASURES,delta))))
            for i in rows[active]:
                decisions.append(dict(seed=seed,stage=stage,world=w,day=days[i],member=c.member[i],probability=probs[w][0,i],
                                      before_probability=probs[w][1,i],correct=chosen[0,i]==label,before_correct=chosen[1,i]==label,
                                      raw_mask=masks[w][0,i],refit_mask=masks[w][1,i],mask=path[i]))
    assert prior.gate.hashes(study.checkpoint) == initial_hash
    for name, records in (("metrics", metrics), ("decisions", decisions), ("bounds", bounds), ("rules", calibration)):
        pd.DataFrame(records).to_csv(study.out/f"{name}.csv", index=False)
    print(seed,"verified",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    test()
    if args.seed is not None:
        run(args.root, args.seed, args.smoke)
    else:
        for name in ("metrics", "decisions", "bounds", "rules"):
            table = pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            table.to_csv(HERE/f"{name}.csv",index=False)
            if name == "metrics":
                table[table.method.isin(METHODS)].groupby(["seed","method","stage"]).half.all().to_csv(HERE/"by_seed.csv")
