"""Place the same execution-time airflow constraint on rules and frozen networks."""
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e236"))
from rules import RULES, base

OUT = base.ROOT / "e237"
CONTROL = base.f.command


def restricted(request, neutral, q):
    return np.maximum(request, np.minimum(neutral, q))


def jitter(draw, days):
    return np.random.default_rng(23100 + draw).normal(0, .001, (days, 7))


def rollout_rule(name, env, model, floor, noise):
    threshold, factor = RULES[name]
    history = []
    for step in range(95):
        if step < 84 and step % 12 == 0:
            mult = np.where(env.state[:, 0] <= threshold, factor, 1.)
            mult = np.clip(mult+noise[:, step//12], .7, 1.3)
        flow = base.f.command(model, env.state, env.x["exo"][:, step], mult if step < 84 else 1., floor)
        _, _, _, done, info = env.step(base.f.park.air_to_action(flow))
        history.append(np.column_stack([info["air"], env.state[:,0], env.state[:,2:].max(1)]))
    assert done
    return np.stack(history, 1)


def main(world, name, seed):
    train, days, env, floor = base.world(world)
    q = np.quantile(np.concatenate([env.day_data[d]["air"][:95] for d in train]), .05)
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    eps = [(d,4) for d in days]
    n = len(days)
    agent = None
    if name not in RULES:
        agent = base.make_agent(name, seed)
        agent.load(base.OUT / name / f"seed{seed}/last")
    dest = OUT / world / f"{name}_{seed}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    archive = (base.ROOT / "e236" / f"{world}_{name}.npz" if agent is None else
               base.OUT / "main_eval" / name / f"seed{seed}" / f"dev_{world}.npz")
    requested, neutral = [], []

    def limit(model, state, exo, multiplier, floor):
        u = CONTROL(model,state,exo,multiplier,floor)
        b = CONTROL(model,state,exo,1.,floor)
        requested.append(u.copy())
        neutral.append(b.copy())
        return restricted(u,b,q)

    def batches():
        if agent is None:
            env.reset(eps*9)
            noise = np.concatenate([np.zeros((n,7))]+[jitter(d,n) for d in range(8)])
            yield rollout_rule(name,env,model,floor,noise)
        else:
            for draws in ([-1],[0,1],[2,3],[4,5],[6,7]):
                env.reset(eps*len(draws))
                noise = None if draws==[-1] else np.concatenate([jitter(d,n) for d in draws])
                _, h, _ = base.roll(agent,env,model,floor,False,multiplier_noise=noise)
                yield h

    with np.load(archive) as z:
        np.testing.assert_array_equal(z["day"], days)
        if agent is None:
            old = z["trace"]
            pre = np.stack([base.metrics(draw) for draw in old])
        else:
            pre = z["metrics"]
        # One network per arm and every distinct rule verify the untouched path.
        if seed in (-1,8):
            original = np.concatenate(list(batches())).reshape(9,n,95,3)
            if agent is None:
                np.testing.assert_allclose(original,old,atol=1e-8,rtol=0)
            else:
                np.testing.assert_allclose(original[0],z["clean"],atol=1e-8,rtol=0)
                np.testing.assert_allclose(np.stack([base.metrics(h) for h in original]),pre,atol=1e-8,rtol=0)
    outputs, proposals, references = [], [], []
    with patch.object(base.f, "command", limit):
        for h in batches():
            outputs.append(h)
            proposals.append(np.stack(requested,1))
            references.append(np.stack(neutral,1))
            requested.clear()
            neutral.clear()
    trace = np.concatenate(outputs).reshape(9,n,95,3)
    u,b = [np.concatenate(xs).reshape(9,n,95) for xs in (proposals,references)]
    np.testing.assert_allclose(trace[:,:,:,0],restricted(u,b,q),rtol=0,atol=.002)
    np.testing.assert_array_equal(u[:,:,84:],b[:,:,84:])
    if name=="neutral":
        np.testing.assert_allclose(trace[0],old[0],rtol=0,atol=1e-8)
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(tmp, day=days,trace=trace,requested=u,neutral_request=b,q=q,before=pre)
    tmp.replace(dest)
    print(world,name,seed,flush=True)


if __name__ == "__main__":
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
