"""Evaluate the same receding-horizon decisions with different forecast inputs."""
import argparse
from pathlib import Path
import os
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1134"))
import lookahead as base

ROOT = base.ROOT
OUT = Path(os.getenv("E1135_OUT", ROOT/"e1135"))
MODES = ("full","share","persist","clock")
QS = base.QS
FIELDS = [0,1,4,5,6,7,8]


class Calendar:
    def __init__(self, env):
        with np.load(ROOT/"e1112/train.npz") as z:
            self.days = z["day"]
            self.members = z["member"]
        assert len(self.days) == len(set(self.days)) == 81
        self.inputs = np.stack([env.day_data[d]["exo"] for d in self.days])
        self.total = self.inputs.sum(axis=0)
        self.means = self.inputs.mean(axis=0)
        self.index = {day:i for i,day in enumerate(self.days)}

    def profiles(self, days):
        return np.stack([(self.total-self.inputs[self.index[d]])/(len(self.days)-1)
                         if d in self.index else self.means for d in days])


def prepare_branch(env, indices, mode, calendar):
    branch = base.scenario(env, indices)
    t = branch.t
    if mode == "full":
        return branch
    branch.x["frac"][:,t:] = branch.x["frac"][:,t-1:t]
    if mode == "share":
        return branch
    exo = branch.x["exo"]
    profiles = calendar.profiles([d for d,_ in branch.episodes])
    replacement = exo[:,t:t+1,FIELDS] if mode == "persist" else profiles[:,t+1:,FIELDS]
    exo[:,t+1:,FIELDS] = replacement
    exo[:,t+1:,2:4] = profiles[:,t+1:,2:4]
    return branch


def daily_score(env, indices, mode, calendar, models, fb, floor):
    branch = prepare_branch(env,indices,mode,calendar)
    return base.forecast(branch,np.arange(len(indices)),models,fb,floor)[1]


def verify_mask(env, calendar):
    ids = np.array([0,1,2])
    changed = base.scenario(env, ids)
    changed.x["exo"][:,env.t+1:] += 3000
    changed.x["frac"][:,env.t:] = .2
    for mode in ("persist","clock"):
        clean = prepare_branch(env,ids,mode,calendar)
        poisoned = prepare_branch(changed,ids,mode,calendar)
        for key in ("exo","frac"):
            np.testing.assert_array_equal(clean.x[key],poisoned.x[key])
        np.testing.assert_array_equal(clean.x["exo"][:,env.t],env.x["exo"][ids,env.t])
        if mode == "clock":
            for i,(day,_) in enumerate(clean.episodes):
                direct = [env.day_data[d]["exo"][env.t+1] for d in calendar.days if d!=day]
                np.testing.assert_allclose(clean.x["exo"][i,env.t+1],np.mean(direct,axis=0),atol=1e-11)


def save(name, **payload):
    OUT.mkdir(parents=True,exist_ok=True)
    temp=OUT/(name+".part.npz")
    np.savez_compressed(temp,**payload)
    temp.replace(OUT/(name+".npz"))


def train(fit):
    env,floor,fb=base.setup()
    model,digest=base.REF.load_dynamics(env,fit)
    calendar=Calendar(env)
    env.reset([(d,m) for d in calendar.days for m in calendar.members])
    scores=[]
    for stage in range(1,7):
        for _ in range(12):
            base.advance(env,fb,1.,floor)
        if stage==1:
            verify_mask(env,calendar)
        ids=np.arange(len(env.state))
        scores.append([daily_score(env,ids,mode,calendar,[model],fb,floor) for mode in MODES])
    scores=np.stack(scores)
    with np.load(ROOT/f"e1134/train_{fit}.npz") as old:
        np.testing.assert_array_equal(old["day"],calendar.days)
        np.testing.assert_array_equal(old["scores"][:,1],scores[:,0])
    save(f"train_{fit}",scores=scores,day=calendar.days,digest=digest,modes=MODES)
    print("train",fit,flush=True)


def calibrate():
    scores=[]
    for key in base.OLD:
        with np.load(OUT/f"train_{key}.npz") as f:
            scores.append(f["scores"])
    cuts=np.quantile(np.mean(scores,axis=0),np.array(QS)/100,axis=-1)
    with np.load(ROOT/"e1134/cutoffs.npz") as f:
        np.testing.assert_array_equal(cuts[:,:,0],f["cuts"][:,:,1])
    save("cuts",cuts=cuts,quantiles=QS,modes=MODES)


def evaluate(fit):
    env,floor,fb=base.setup()
    calendar=Calendar(env)
    models=[base.REF.load_dynamics(env,key)[0] for key in base.OLD]
    env.dyn,digest=base.previous.dynamics(env,fit)
    with np.load(ROOT/f"e1134/eval_{fit}.npz") as old:
        days=old["day"]
    assert len(days)==27 and not set(days)&set(calendar.days)
    episodes=[(d,m) for d in days for m in range(5)]
    n=len(episodes)
    with np.load(OUT/"cuts.npz") as f:
        cuts=f["cuts"]
    traces=[]; choices=[]; scores=[]
    for mi,mode in enumerate(MODES):
        env.reset(episodes*len(QS))
        trace=np.empty((len(QS),n,95,3))
        action=np.zeros((len(QS),n,6),bool)
        score=np.empty_like(action,dtype=float)
        for t in range(95):
            stage,offset=divmod(t,12)
            if 1<=stage<=6 and offset==0:
                if stage==1 and mode=="persist":
                    verify_mask(env,calendar)
                key=np.column_stack((np.tile(np.arange(n),len(QS)),env.state,env.prev_air,env.prev_zone))
                _,ids,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
                forecast=daily_score(env,ids,mode,calendar,models,fb,floor)[inv].reshape(len(QS),n)
                score[:,:,stage-1]=forecast
                action[:,:,stage-1]=forecast<=cuts[:,stage-1,mi,None]
            scale=np.where(action[:,:,stage-1].ravel(),.9,1.) if 12<=t<84 else 1.
            _,v=base.advance(env,fb,scale,floor)
            trace[:,:,t]=v.reshape(len(QS),n,3)
        if mode=="full":
            with np.load(ROOT/f"e1134/eval_{fit}.npz") as old:
                for key,value in [("actions",action),("trace",trace),("scores",score)]:
                    np.testing.assert_array_equal(value,old[key][5:])
        assert np.isfinite(trace).all() and np.isfinite(score).all()
        traces.append(trace);choices.append(action);scores.append(score)
        print("eval",fit,mode,flush=True)
    save(f"eval_{fit}",day=days,digest=digest,modes=MODES,quantiles=QS,
         actions=choices,scores=scores,trace=traces)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode", choices=("train","cuts","eval"))
    p.add_argument("fit", type=int, nargs="?")
    a=p.parse_args()
    if a.mode=="train" and a.fit in base.OLD:
        train(a.fit)
    elif a.mode=="cuts":
        calibrate()
    elif a.mode=="eval" and a.fit in base.previous.prev.SEEDS:
        evaluate(a.fit)
    else:
        p.error("unexpected fit")
