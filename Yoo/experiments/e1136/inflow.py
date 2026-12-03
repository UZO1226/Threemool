"""Keep recorded zonal allocation in forecasts while masking future influent."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1135"))
import masked
from masked import base

RAW = Path(os.getenv("E1136_OUT", base.ROOT / "e1136"))
MODES = ("persist", "clock")


def score(env, rows, mode, calendar, models, controller, floor):
    fork = masked.prepare_branch(env, rows, mode, calendar)
    fork.x["frac"] = env.x["frac"][rows].copy()
    return base.forecast(fork, np.arange(len(rows)), models, controller, floor)[1]


def save(name, **values):
    RAW.mkdir(exist_ok=True, parents=True)
    tmp = RAW / (name + ".part.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(RAW / (name + ".npz"))


def train(fit):
    env, floor, controller = base.setup()
    model, digest = base.REF.load_dynamics(env, fit)
    calendar = masked.Calendar(env)
    env.reset([(d, m) for d in calendar.days for m in calendar.members])
    stages = []
    for stage in range(6):
        for _ in range(12):
            base.advance(env, controller, 1., floor)
        ids = np.arange(len(env.state))
        if stage == 0:
            poisoned = base.scenario(env, ids[:2])
            poisoned.x["exo"][:,env.t+1:] += 1234.
            for mode in MODES:
                original = score(env, ids[:2], mode, calendar, [model], controller, floor)
                changed = score(poisoned, ids[:2], mode, calendar, [model], controller, floor)
                np.testing.assert_array_equal(original, changed)
        stages.append([score(env, ids, mode, calendar, [model], controller, floor) for mode in MODES])
    save(f"train_{fit}", scores=np.stack(stages), day=calendar.days, digest=digest, modes=MODES)


def cutoffs():
    scores = []
    for fit in base.OLD:
        with np.load(RAW / f"train_{fit}.npz") as z:
            scores.append(z["scores"])
    return np.quantile(np.mean(scores, axis=0), np.array(base.QS)/100, axis=-1)


def evaluate(fit):
    cuts = np.loadtxt(HERE / "cutoffs.csv", delimiter=",").reshape(5,6,2)
    np.testing.assert_array_equal(cutoffs(), cuts)
    env, floor, controller = base.setup()
    env.dyn, digest = base.previous.dynamics(env, fit)
    models = [base.REF.load_dynamics(env, key)[0] for key in base.OLD]
    calendar = masked.Calendar(env)
    with np.load(base.ROOT / f"e1135/eval_{fit}.npz") as old:
        days = old["day"]
        assert old["digest"] == digest
    assert len(days)==27 and not set(days)&set(calendar.days)
    episodes = [(day,m) for day in days for m in range(5)]
    n = len(episodes)
    trajectories, decisions, forecasts = [], [], []
    for mi, mode in enumerate(MODES):
        env.reset(episodes * len(base.QS))
        shape = (len(base.QS),n,6)
        scores = np.empty(shape)
        actions = np.zeros(shape, dtype=bool)
        trace = []
        for t in range(95):
            stage, offset = divmod(t,12)
            if 1<=stage<=6 and offset==0:
                # Different thresholds can reach the same state in the same episode.
                keys = np.column_stack((np.tile(np.arange(n),len(base.QS)),env.state,env.prev_zone,env.prev_air))
                _, ids, inverse = np.unique(keys,axis=0,return_index=True,return_inverse=True)
                values = score(env,ids,mode,calendar,models,controller,floor)[inverse].reshape(len(base.QS),n)
                scores[:,:,stage-1] = values
                actions[:,:,stage-1] = values<=cuts[:,stage-1,mi,None]
            scale = np.where(actions[:,:,stage-1].ravel(),.9,1.) if 12<=t<84 else 1.
            _, outcome = base.advance(env,controller,scale,floor)
            trace.append(outcome.reshape(len(base.QS),n,3))
        trajectories.append(np.stack(trace,axis=2))
        forecasts.append(scores)
        decisions.append(actions)
        print(fit, mode, flush=True)
    save(f"eval_{fit}", day=days, modes=MODES, quantiles=base.QS, digest=digest,
         actions=decisions, scores=forecasts, trace=trajectories)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("job",choices=["train","freeze","eval"])
    parser.add_argument("fit",type=int,nargs="?")
    args=parser.parse_args()
    if args.job=="train" and args.fit in base.OLD:
        train(args.fit)
    elif args.job=="freeze" and args.fit is None:
        path=HERE/"cutoffs.csv"
        values=cutoffs().reshape(-1,2)
        if path.exists():
            np.testing.assert_array_equal(values,np.loadtxt(path,delimiter=","))
        else:
            np.savetxt(path,values,delimiter=",",fmt="%.17g")
    elif args.job=="eval" and args.fit in base.previous.prev.SEEDS:
        evaluate(args.fit)
    else:
        parser.error("Unexpected fit")
