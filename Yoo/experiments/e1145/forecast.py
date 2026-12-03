"""Cross-fit the forecast calendar and score thresholds by contiguous date block."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e1135"))
import masked
base = masked.base
ROOT = base.ROOT
RAW = Path(os.getenv("E1145_OUT", ROOT/"e1145"))
TABLES = Path(os.getenv("E1145_TABLES", HERE))
MODES = ("full", "persist", "clock")
QS = np.array(base.QS)
FITS = base.previous.prev.SEEDS


class Calendar(masked.Calendar):
    def __init__(self, env, days):
        self.days = days
        self.inputs = np.stack([env.day_data[d]["exo"] for d in days])
        self.total = self.inputs.sum(0)
        self.means = self.inputs.mean(0)
        self.index = {day:i for i,day in enumerate(days)}


def split(fold):
    with np.load(ROOT/"e1112/train.npz") as source:
        days, members = source["day"], source["member"]
    held = np.array_split(np.arange(len(days)), 3)[fold]
    train = np.setdiff1d(np.arange(len(days)), held)
    assert len(train)==54 and len(held)==27 and not set(days[train]) & set(days[held])
    return days, members, train, held


def save(path, **fields):
    RAW.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **fields)
    tmp.replace(path)


def calibrate(fit):
    env, floor, fb = base.setup()
    model, digest = base.REF.load_dynamics(env, fit)
    for fold in range(3):
        days, members, train, held = split(fold)
        cal = Calendar(env, days[train])
        path = RAW/f"cal_{fit}_{fold}.npz"
        with np.load(ROOT/f"e1134/train_{fit}.npz") as prev:
            np.testing.assert_array_equal(prev["day"], days)
            np.testing.assert_array_equal(prev["member"], members)
            assert prev["digest"].item() == digest
            full = prev["scores"][:,1].reshape(6,81,4)[:,train].reshape(6,-1)
        env.reset([(d,m) for d in days[train] for m in members])
        scores = []
        for j in range(6):
            for _ in range(12):
                base.advance(env, fb, 1., floor)
            ids = np.arange(len(env.state))
            if j==0:
                masked.verify_mask(env, cal)
            scores.append([full[j]]+[masked.daily_score(env,ids,mode,cal,[model],fb,floor)
                                     for mode in MODES[1:]])
        save(path, train=days[train], held=days[held], scores=scores, digest=digest, modes=MODES)
        print("calibrated",fit,fold,flush=True)


def thresholds():
    for fold in range(3):
        panels=[]
        days, _, train, held=split(fold)
        for fit in base.OLD:
            with np.load(RAW/f"cal_{fit}_{fold}.npz") as z:
                np.testing.assert_array_equal(z["train"],days[train])
                np.testing.assert_array_equal(z["held"],days[held])
                panels.append(z["scores"])
        cuts=np.quantile(np.mean(panels,axis=0),QS/100,axis=-1)
        assert cuts.shape==(5,6,3) and np.isfinite(cuts).all()
        save(RAW/f"cuts_{fold}.npz", train=days[train],held=days[held],cuts=cuts,qs=QS,modes=MODES)


def run_policy(env, floor, fb, models, cal, days, mode, cuts, check_mask=False):
    episodes = [(d,m) for d in days for m in range(5)]
    n=len(episodes)
    env.reset(episodes*len(QS))
    acts=np.zeros((len(QS),n,6),bool)
    scores=np.empty(acts.shape)
    trace=np.empty((len(QS),n,95,3))
    episode_id=np.tile(np.arange(n),len(QS))
    for t in range(95):
        j, offset=divmod(t,12)
        if 1<=j<=6 and offset==0:
            if check_mask and j==1:
                masked.verify_mask(env,cal)
            key=np.column_stack((episode_id,env.state,env.prev_air,env.prev_zone))
            _,ids,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
            values=masked.daily_score(env,ids,mode,cal,models,fb,floor)
            score=values[inv].reshape(len(QS),n)
            scores[:,:,j-1]=score
            acts[:,:,j-1]=score<=cuts[:,j-1,None]
        scale=np.where(acts[:,:,j-1].ravel(),.9,1.) if 12<=t<84 else 1.
        _,v=base.advance(env,fb,scale,floor)
        trace[:,:,t]=v.reshape(len(QS),n,3)
    assert np.isfinite(trace).all() and np.isfinite(scores).all()
    return acts,scores,trace


def evaluate(fit, smoke=False):
    env,floor,fb=base.setup()
    models=[base.REF.load_dynamics(env,k)[0] for k in base.OLD]
    env.dyn,digest=base.previous.dynamics(env,fit)
    if smoke:
        days,_,train,_=split(0)
        with np.load(ROOT/f"e1134/eval_{fit}.npz") as z,np.load(ROOT/"e1134/cutoffs.npz") as c:
            acts,scores,trace=run_policy(env,floor,fb,models,Calendar(env,days[train]),z["day"][:1],
                                         "full",c["cuts"][:,:,1],True)
            for arr,k in [(acts,"actions"),(scores,"scores"),(trace,"trace")]:
                np.testing.assert_array_equal(arr,z[k][5:,:5])
        print("e1134 full paths and two input masks verified",flush=True)
        return
    with np.load(ROOT/f"e1143/fit_{fit}.npz") as z:
        library=z["metrics"]
        dates=z["day"]
        assert z["digest"].item()==digest
    for fold in range(3):
        days,_,train,held=split(fold)
        np.testing.assert_array_equal(dates,days)
        cal=Calendar(env,days[train])
        with np.load(RAW/f"cuts_{fold}.npz") as z:
            cuts=z["cuts"]
            np.testing.assert_array_equal(z["held"],days[held])
        idx=(held[:,None]*5+np.arange(5)).ravel()
        for mi,mode in enumerate(MODES):
            path=RAW/f"eval_{fit}_{fold}_{mode}.npz"
            acts,scores,trace=run_policy(env,floor,fb,models,cal,days[held],mode,cuts[:,:,mi],
                                         check_mask=mi==1)
            codes=acts@(1<<np.arange(6))
            metrics=base.REF.metrics(trace)
            np.testing.assert_array_equal(metrics,library[codes,idx])
            save(path, codes=codes,scores=scores,metrics=metrics,day=days[held],digest=digest)
            print("evaluated",fit,fold,mode,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("smoke","calibrate","thresholds","evaluate"))
    p.add_argument("fit",type=int,nargs="?")
    args=p.parse_args()
    if args.phase=="thresholds":
        thresholds()
    elif args.phase=="smoke":
        evaluate(FITS[0],True)
    elif args.phase=="calibrate" and args.fit in base.OLD:
        calibrate(args.fit)
    elif args.phase=="evaluate" and args.fit in FITS:
        evaluate(args.fit)
    else:
        p.error("unknown fit")
