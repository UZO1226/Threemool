"""Compare actual training dynamics members with the same slots in eight refits."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1139"))
from assess import stats
from periods import PERIODS, REF, ROOT, RULES, replay

OUT = Path(os.getenv("E1140_OUT", ROOT / "e1140"))
TABLES = Path(os.getenv("E1140_TABLES", HERE))
LABELS = np.array([a for a, _, _ in RULES])
SETTINGS = np.array([q for _, q, _ in RULES])


def source_replay():
    with np.load(ROOT / "e1107/train.npz") as training:
        days = training["day"][::4]
        np.testing.assert_array_equal(training["day"], np.repeat(days, 4))
        np.testing.assert_array_equal(training["member"], np.tile(np.arange(4), len(days)))
    env, floor, digest, controller, obs = replay.prev.old.start(0, days, range(5), len(RULES))
    with np.load(REF.OUT / "calibration.npz") as z:
        refs = dict(z)
        np.testing.assert_array_equal(refs["day"], days)
    with np.load(replay.prev.old.OUT / "cutoffs.npz") as z:
        cuts = dict(z)
    trace, actions = replay.prev.old.replay_rules(
        env, floor, controller, obs, RULES, REF.bank(), refs, cuts, {}, len(days)*5)
    with np.load(ROOT / "e241/raw_train_neutral.npz") as z:
        keep = np.isin(z["day"], days)
        np.testing.assert_array_equal(z["day"][keep], np.repeat(days, 5))
        np.testing.assert_array_equal(z["member"][keep], np.tile(np.arange(5), len(days)))
        np.testing.assert_array_equal(z["main"][keep], trace[0])
    OUT.mkdir(exist_ok=True, parents=True)
    tmp = OUT / "train_0.part.npz"
    np.savez_compressed(tmp, day=days, arm=LABELS, q=SETTINGS, digest=digest,
                        trace=trace, actions=actions)
    tmp.replace(OUT / "train_0.npz")


def read(period, fit):
    if fit == 0:
        path = OUT / "train_0.npz" if period=="train" else ROOT / f"e1121/{period}_0.npz"
        model = ROOT / "e139/main/prefix108/prepared/surrogate.pkl"
    else:
        path = ROOT / f"e1139/{period}_{fit}.npz"
        model = ROOT / f"e1131/model_{fit}/surrogate.pkl"
    with np.load(path) as z:
        assert z["digest"].item()==hashlib.sha256(model.read_bytes()).hexdigest()
        if fit==0 and period!="train":
            ids = [np.flatnonzero((z["arm"]==a)&(z["q"]==q)&(z["last"]==last)).item()
                   for a,q,last in RULES]
        else:
            ids = np.arange(len(RULES))
        days = z["day"]
        np.testing.assert_array_equal(z["arm"][ids], LABELS)
        np.testing.assert_array_equal(z["setting" if fit else "q"][ids], SETTINGS)
        val = REF.metrics(z["trace"][ids]).reshape(len(RULES),len(days),5,4)
    return days, val


def equal_air(panel, weights, budget):
    mean = np.einsum("bd,adk->bak", weights, panel)
    change = mean - mean[:,:1]
    change[:,:,0] *= -100 / mean[:,0:1,0]
    return {arm:stats.crossing(change[:,LABELS==arm],budget) for arm in ("N","H","F")}


def evaluate():
    matched, contrasts, gaps = [], [], []
    limits = ["point","lo","hi","valid"]
    for period in PERIODS:
        days, original = read(period, 0)
        refits = []
        for fit in replay.prev.SEEDS:
            refit_days, panel = read(period, fit)
            np.testing.assert_array_equal(refit_days, days)
            refits.append(panel)
        weights = stats.weights(days)
        for budget in (1.,1.5):
            differences = {}
            for model, panel in (("original", original), ("refits", np.mean(refits,0))):
                for group, ids in (("first4", [0,1,2,3]), ("fifth", [4]), ("all", list(range(5)))):
                    curves = equal_air(panel[:,:,ids,:].mean(2),weights,budget)
                    for arm, values in curves.items():
                        for j, metric in enumerate(stats.METRICS):
                            matched.append([period,budget,model,group,arm,metric,*stats.summary(values[:,j])])
                    for left in ("N","H"):
                        g = curves[left][:,1]-curves["F"][:,1]
                        differences[model,group,left] = g
                        contrasts.append([period,budget,model,group,left+"-F",*stats.summary(g)])
            for left in ("N","H"):
                ds = {}
                for model in ("original","refits"):
                    ds[model] = differences[model,"first4",left]-differences[model,"fifth",left]
                    gaps.append([period,budget,model,left+"-F",*stats.summary(ds[model])])
                gaps.append([period,budget,"original_minus_refits",left+"-F",*stats.summary(ds["original"]-ds["refits"])])
    TABLES.mkdir(exist_ok=True,parents=True)
    for name,rows,cols in [
        ("matched",matched,["period","budget","model","group","arm","metric"]),
        ("contrasts",contrasts,["period","budget","model","group","contrast"]),
        ("gaps",gaps,["period","budget","model","contrast"])]:
        frame=pd.DataFrame(rows,columns=[*cols,*limits])
        frame.to_csv(TABLES / f"{name}.csv",index=False)
    primary = frame.query("period=='train' and budget==1 and contrast=='N-F' and model!='refits'")
    assert len(primary)==2
    decision = bool((primary.valid==399).all() and (primary.lo>0).all() and primary.point.notna().all())
    (TABLES / "verdict.json").write_text(json.dumps(dict(source_member_advantage=decision))+"\n")
    print(primary.to_string(index=False),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    source_replay()
    evaluate()
