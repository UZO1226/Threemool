"""Replay the DO gate and a randomized frequency-matched comparator."""
from copy import copy
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e244"))
import timing

base = timing.base
OUT = base.ROOT / "e246"


def select_placebo(eligible, reference, chosen, priority):
    rates = np.divide(chosen.sum(0), reference.sum(0), out=np.zeros(5), where=reference.sum(0)>0)
    counts = np.rint(rates * eligible.sum(0)).astype(int)
    order = np.argsort(np.where(eligible, priority[:, None], np.inf), axis=0)
    selected = np.argsort(order, axis=0) < counts
    assert np.all(~selected | eligible)
    return selected


def simulate(template, eps, feedback, floor, draw, threshold):
    n = len(eps)//5
    envs = [copy(template), copy(template)]
    for env in envs:
        env.reset(eps)
    noise = timing.block_noise(draw, n).repeat(5, axis=0)
    priority = np.random.default_rng(24600+timing.DRAWS.index(draw)).random((n,7))
    history = [[], []]
    decisions = []
    for t in range(95):
        if t<84 and t%12==0:
            eligible = [(env.state[:,0]>.3).reshape(n,5) for env in envs]
            current_do = envs[0].state[:,2:].max(1).reshape(n,5)
            gate = eligible[0] & (current_do<=threshold)
            placebo = select_placebo(eligible[1],eligible[0],gate,priority[:,t//12])
            choices = (gate, placebo)
            decisions.append(np.stack([*eligible, *choices],axis=-1))
        for k, env in enumerate(envs):
            scale = 1.
            if t<84:
                phase = 1.1 if t%12<6 else .9
                scale = np.where(eligible[k], np.where(choices[k],phase,1.), .9).ravel() + noise[:,t//12]
            flow = timing.cp.it.limited(feedback,env.state,env.x["exo"][:,t],scale,floor)
            _,_,_,done,info = env.step(base.f.park.air_to_action(flow))
            history[k].append(np.c_[info["air"],env.state[:,0],env.state[:,2:].max(1)])
    assert done
    return np.stack([np.stack(h,1) for h in history]), np.stack(decisions,2)


def run(world, split, smoke=False):
    train,dev,env,floor = base.world(world)
    days = train if split=="train" else dev
    model = joblib.load(base.ROOT/"e225/feedback.joblib")
    eps = [(d,m) for d in days for m in range(5)]
    if smoke:
        for threshold,phase in [(-np.inf,0),(np.inf,1)]:
            h,_ = simulate(env,eps[:15],model,floor,-1,threshold)
            with np.load(timing.OUT/f"{world}_{split}_1_{phase}.npz") as old:
                for arm in h:
                    np.testing.assert_array_equal(arm,old["trace"][:15])
        return
    results, selections = [], []
    for draw in timing.DRAWS:
        h, marks = simulate(env,eps,model,floor,draw,.65)
        if draw == -1:
            clean = h
        results.append(base.metrics(h))
        selections.append(marks)
    OUT.mkdir(exist_ok=True)
    path = OUT/f"{world}_{split}.npz"
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp,metrics=np.stack(results), decisions=np.stack(selections),
                        clean=clean, day=[d for d,_ in eps], member=[m for _,m in eps],draw=timing.DRAWS)
    tmp.replace(path)
    print(world,split,len(days),len(results),flush=True)


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2],"smoke" in sys.argv[3:])
