"""Paired input ablation with the same daily cost, initialization and control interface."""
from pathlib import Path
from unittest.mock import patch
import shutil
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e234"))
from representation_trial import base, signed

ROOT = base.ROOT / "e238"
REFERENCE = base.OUT
ORIGINAL_AGENT = base.make_agent
STEPS = (195, 210, 225, 240)
INPUTS = ("all", "nh4")


class NH4Norm(base.RunningNorm):
    def __call__(self, x):
        normalized = super().__call__(x)
        normalized[..., 1:] = 0.
        return normalized


def limited(model, state, exo, scale, lower):
    prediction = model.predict(base.f.features(state, exo))
    bound = lower[np.searchsorted(base.f.BINS, state[:, 0].astype(np.float32))]
    neutral = np.clip(np.maximum(prediction, bound), 0., 9000.)
    requested = np.clip(np.maximum(prediction*scale, bound), 0., 9000.)
    return np.maximum(requested, .9*neutral)


def make(mode, seed):
    agent = ORIGINAL_AGENT("ppo", seed)
    if mode == "nh4":
        norm = NH4Norm(13)
        norm.load(agent.obs_normalizer.state())
        agent.obs_normalizer = norm
    return agent


def prepare():
    for mode in INPUTS:
        folder = ROOT / mode
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ("neutral.npz", "normalizer.json"):
            shutil.copyfile(REFERENCE/filename,folder/filename)
    a, b = [make(mode,16) for mode in INPUTS]
    x = np.random.default_rng(16).normal(size=(32,13))
    np.testing.assert_array_equal(a.obs_normalizer(x)[:,0],b.obs_normalizer(x)[:,0])
    np.testing.assert_array_equal(b.obs_normalizer(x)[:,1:],0.)
    for name in ("pi","vr","vc"):
        for wa, wb in zip(getattr(a,name).parameters(),getattr(b,name).parameters()):
            assert torch.equal(wa,wb)
    train,_,env,lower=base.world("raw")
    env.reset([(d,0) for d in train])
    model=joblib.load(base.ROOT/"e225/feedback.joblib")
    for scale in (.7,.9,1.,1.3):
        args=(model,env.state,env.x["exo"][:,0])
        np.testing.assert_array_equal(limited(*args,scale,lower),
                                      np.maximum(base.f.command(*args,scale,lower),.9*base.f.command(*args,1.,lower)))
    print("paired weights, mask and conditional execution verified",flush=True)


def train(mode,seed):
    def agent_factory(arm, s):
        agent=make(mode,s)
        update=agent.update
        iteration=0

        def update_and_snapshot(batch):
            nonlocal iteration
            result=update(batch)
            iteration+=1
            if iteration in STEPS:
                agent.save(ROOT/mode/"ppo"/f"seed{s}"/f"step{iteration}")
            return result

        agent.update=update_and_snapshot
        return agent

    with patch.object(base,"OUT",ROOT/mode),patch.object(base,"make_agent",agent_factory),patch.object(base.f,"command",limited):
        base.train_agent("ppo",seed,terminal_cost=lambda actual,ref: 5*signed(actual,ref))


def evaluate(mode,seed):
    model=joblib.load(base.ROOT/"e225/feedback.joblib")
    for world in ("raw","refit"):
        _,days,env,lower=base.world(world)
        eps=[(day,4) for day in days]
        n=len(days)
        agent=None if mode=="rule" else make(mode,seed)
        for step in ((0,) if agent is None else STEPS):
            dest=ROOT/"eval"/world/mode/f"seed{seed}"/f"step{step}.npz"
            if dest.exists():
                continue
            if agent is not None:
                agent.load(ROOT/mode/"ppo"/f"seed{seed}"/f"step{step}")
            metrics=[]
            for draws in ([-1],[0,1],[2,3],[4,5],[6,7]):
                env.reset(eps*len(draws))
                noise=None if draws==[-1] else np.concatenate([np.random.default_rng(23100+i).normal(0,.001,(n,7)) for i in draws])
                if agent is None:
                    history=[]
                    for t in range(95):
                        if t<84 and t%12==0:
                            mult=np.where(env.state[:,0]<=.3,.9,1.)
                            if noise is not None:
                                mult=np.clip(mult+noise[:,t//12],.7,1.3)
                        flow=limited(model,env.state,env.x["exo"][:,t],mult if t<84 else 1.,lower)
                        _,_,_,_,info=env.step(base.f.park.air_to_action(flow))
                        history.append(np.c_[info["air"],env.state[:,0],env.state[:,2:].max(1)])
                    h=np.stack(history,1)
                else:
                    with patch.object(base.f,"command",limited):
                        _,h,_=base.roll(agent,env,model,lower,False,multiplier_noise=noise)
                metrics.extend(np.split(base.metrics(h),len(draws)))
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(".part.npz")
            np.savez_compressed(tmp,day=days,metrics=metrics)
            tmp.replace(dest)
    print("evaluated",mode,seed,flush=True)


if __name__=="__main__":
    task=sys.argv[1]
    if task=="prepare":
        prepare()
    elif task=="train":
        train(sys.argv[2],int(sys.argv[3]))
    elif task=="evaluate":
        evaluate(sys.argv[2],int(sys.argv[3]))
    else:
        raise ValueError(task)
