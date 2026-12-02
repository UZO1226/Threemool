"""Matched training and crossed execution of neutral-relative aeration policies."""
from pathlib import Path
from unittest.mock import patch
import shutil
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e238"))
import input_trial as it

base = it.base
OUT = base.ROOT/"e239"
ARMS = ("allow","cut")
DRAWS = (-1,23901,23902)


def capped(model,state,exo,scale,lower):
    # Both the neutral and the unmodified request use e225's saturation and lower bound.
    pred=model.predict(base.f.features(state,exo))
    band=lower[np.searchsorted(base.f.BINS,state[:,0].astype(np.float32))]
    neutral=np.clip(np.maximum(pred,band),0.,9000.)
    req=np.clip(np.maximum(pred*scale,band),0.,9000.)
    return np.clip(req,.9*neutral,neutral)


def prepare():
    for arm in ARMS:
        folder=OUT/arm/"all"
        folder.mkdir(parents=True,exist_ok=True)
        for file in ("neutral.npz","normalizer.json"):
            shutil.copyfile(it.REFERENCE/file,folder/file)
    train,_,env,floor=base.world("raw")
    env.reset([(d,4) for d in train])
    model=joblib.load(base.ROOT/"e225/feedback.joblib")
    for scale in [.7,.9,1.,1.3]:
        args=(model,env.state,env.x["exo"][:,0])
        np.testing.assert_allclose(capped(*args,scale,floor),
            np.minimum(it.limited(*args,scale,floor),base.f.command(*args,1.,floor)),atol=1e-9,rtol=0)
    print("execution and neutral checks passed",flush=True)


def train(arm,seed):
    method=it.limited if arm=="allow" else capped
    with patch.object(it,"ROOT",OUT/arm),patch.object(it,"limited",method):
        it.train("all",seed)


def rule_roll(env,model,floor,threshold,noise,method):
    history=[]
    for t in range(95):
        if t<84 and t%12==0:
            mult=np.where(env.state[:,0]<=threshold,.9,1.)+noise[:,t//12]
        scale=1. if threshold is None or t>=84 else mult
        flow=method(model,env.state,env.x["exo"][:,t],scale,floor)
        _,_,_,done,info=env.step(base.f.park.air_to_action(flow))
        history.append(np.c_[info["air"],env.state[:,0],env.state[:,2:].max(1)])
    assert done
    return np.stack(history,1)


def evaluate(arm,seed):
    model=joblib.load(base.ROOT/"e225/feedback.joblib")
    is_rule=arm in ("neutral","rule03","rule20")
    agent=None if is_rule else it.make("all",seed)
    for world in ("raw","refit"):
        dest=OUT/"eval"/world/f"{arm}_{seed}.npz"
        if dest.exists():
            continue
        train_days,dev_days,env,floor=base.world(world)
        splits=[("train",train_days),("dev",dev_days)] if world=="raw" else [("dev",dev_days)]
        members=[0,4] if world=="raw" else [4]
        eps=[(d,m) for _,days in splits for d in days for m in members]
        noise=np.concatenate([np.concatenate([np.repeat(np.zeros((len(days),7)) if draw==-1 else
                  np.random.default_rng(draw).normal(0,.001,(len(days),7)),len(members),axis=0)
                  for _,days in splits]) for draw in DRAWS])
        arrays={}
        for step in ([0] if is_rule else it.STEPS):
            if agent is not None:
                agent.load(OUT/arm/"all/ppo"/f"seed{seed}"/f"step{step}")
            for execution in (["cut"] if is_rule else ARMS):
                env.reset(eps*len(DRAWS))
                method=it.limited if execution=="allow" else capped
                if is_rule:
                    threshold={"neutral":-np.inf,"rule03":.3,"rule20":2.}[arm]
                    h=rule_roll(env,model,floor,threshold,noise if arm!="neutral" else np.zeros_like(noise),method)
                else:
                    with patch.object(base.f,"command",method):
                        _,h,_=base.roll(agent,env,model,floor,False,multiplier_noise=noise)
                arrays[f"{execution}_{step}"]=base.metrics(h).reshape(len(DRAWS),len(eps),4)
        if arm=="neutral":
            np.testing.assert_array_equal(arrays["cut_0"][0],arrays["cut_0"][1])
            with np.load(base.ROOT/f"e236/{world}_neutral.npz") as z:
                dev4=[i for i,(d,m) in enumerate(eps) if d in dev_days and m==4]
                np.testing.assert_array_equal(z["day"],[eps[i][0] for i in dev4])
                np.testing.assert_allclose(base.metrics(z["trace"][0]),arrays["cut_0"][0,dev4],atol=1e-8,rtol=0)
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(".part.npz")
        np.savez_compressed(tmp,day=[d for d,_ in eps],member=[m for _,m in eps],
                            split=[k for k,days in splits for _ in days for m in members],**arrays)
        tmp.replace(dest)
        print("evaluated",world,arm,seed,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    elif sys.argv[1]=="train":
        train(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=="eval":
        evaluate(sys.argv[2],int(sys.argv[3]))
    else:
        raise ValueError(sys.argv[1])
