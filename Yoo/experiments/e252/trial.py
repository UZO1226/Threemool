"""Paired categorical PPO and FCSRL rollouts on the DARROW surrogate."""
from dataclasses import replace
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e250'))
import policies as rules

p, base = rules.p, rules.p.base
OUT = base.ROOT / 'e252'
ARMS = ('ppo', 'frozen', 'full')
CHECKPOINTS = (200, 220, 240)
CFG = replace(base.CONFIG, total_steps=53760, n_env=32, horizon=7, n_chunks=1, cost_limit=.25)


class CategoricalPolicy:
    def dist(self, obs):
        logits = self.pi(self.policy_input(obs))
        return torch.distributions.Categorical(logits=logits.unsqueeze(-2))


class PPO(CategoricalPolicy, base.PPOLagAgent):
    pass


class FCSRL(CategoricalPolicy, base.PPOFCSRLAgent):
    pass


def prepare():
    days, _, env, _ = base.world('raw')
    norm = base.RunningNorm(13)
    t = np.arange(0, 84, 12)
    for day in days[:81]:
        row = env.day_data[day]
        state, ex = row['state'], row['exo'][t]
        prev = row['air'][np.maximum(0, t-1)]
        norm.update(np.c_[state[t], ex[:, 0]/1000, ex[:, 1]/10, ex[:, 2:4], ex[:, 4]/50,
                          prev/9000, state[t, 0]-state[np.maximum(t-1, 0), 0],
                          state[t, 0]-state[np.maximum(t-4, 0), 0]])
    OUT.mkdir(exist_ok=True)
    (OUT/'normalizer.json').write_text(json.dumps(norm.state())+'\n')


def new(arm, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    agent = PPO(13, 4, config=CFG) if arm == 'ppo' else FCSRL(
        13, 4, config=CFG, repr_config=base.RepresentationConfig(frozen=arm == 'frozen'))
    with torch.no_grad():
        agent.pi[-1].weight.zero_()
        agent.pi[-1].bias.zero_()
    agent.obs_normalizer.load(json.loads((OUT/'normalizer.json').read_text()))
    return agent


def rollout(agents, env, model, floor, eps, uniforms, sample, noise=None, refs=None):
    """Each agent sees its own closed-loop trajectory. Dates and random numbers match."""
    env.reset(eps*len(agents))
    n = len(eps)
    obs = env.obs()
    lag = [obs[:, 0].copy() for _ in range(4)]
    norm = agents[0].obs_normalizer

    def features():
        return norm(np.c_[obs, obs[:, 0]-lag[-1], obs[:, 0]-lag[0]]).astype('float32')

    buffers = [{k: [] for k in ('obs', 'act', 'act_exec', 'vr', 'vc', 'logp', 'rew', 'cost', 'obs_next')}
               for _ in agents]
    trace = []
    for block in range(7):
        acts = []
        for i, (agent, x) in enumerate(zip(agents, np.split(features(), len(agents)))):
            with torch.no_grad():
                o = agent._t(x)
                dist = agent.dist(o)
                probs = dist.probs[:, 0].numpy()
                act = ((probs.cumsum(1) < uniforms[block, :, None]).sum(1).clip(0, 3)
                       if sample[i] else probs.argmax(1))
                acts.append(act)
                if refs is not None:
                    vr, vc = agent.values(o)
                    a = agent._t(act[:, None])
                    row = dict(obs=x, act=a.numpy(), act_exec=np.eye(4, dtype='float32')[act],
                               vr=vr.numpy(), vc=vc.numpy(), logp=dist.log_prob(a).sum(-1).numpy())
                    for k, v in row.items():
                        buffers[i][k].append(v)
        actions = np.concatenate(acts)
        start, stop = block*12, 95 if block == 6 else (block+1)*12
        for t in range(start, stop):
            lag = [*lag[1:], obs[:, 0].copy()]
            scale = p.LEVELS[actions, int(t%12 >= 6)] if t < 84 else 1.
            if noise is not None and t < 84:
                scale = scale + np.tile(noise[:, block], len(agents))
            obs, step = p.advance(env, model, scale, floor)
            trace.append(step)
        if refs is not None:
            air = np.stack(trace[start:stop], 1)[:, :, 0]
            for b, x, used in zip(buffers, np.split(features(), len(agents)), np.split(air, len(agents))):
                b['obs_next'].append(x)
                b['rew'].append((refs[:, start:stop, 0]-used).sum(1)/4000)
                b['cost'].append(np.zeros(n))
    hist = np.stack(trace, 1)
    assert env.t == 95
    return buffers, np.stack(np.split(hist, len(agents)))


def update(agent, buffer, trace, refs, seed):
    buffer['cost'][-1] = 5*(trace[:, :, 1]-refs[:, :, 1]).mean(1)
    b = {k: np.asarray(v, dtype='float32') for k, v in buffer.items()}
    end = np.zeros_like(b['cost'])
    end[-1] = 1
    for s, rew, val in [('r', 'rew', 'vr'), ('c', 'cost', 'vc')]:
        following = np.concatenate([b[val][1:], np.zeros_like(b[val][:1])])
        b['adv_'+s], b['ret_'+s] = base.gae(b[rew], b[val], following, end, 1., .95)
    b['feasi'] = base.feasibility_targets(b['cost'], np.zeros_like(end), end, end, .9)
    torch.manual_seed(seed)
    info = agent.update({k: v.reshape(-1, *v.shape[2:]) for k, v in b.items()})
    cost = b['cost'][-1].mean().item()
    agent.pid.update(cost, CFG.cost_limit)
    agent.lagrg = agent.pid.get_lagrg()
    assert np.isfinite(list(info.values())).all()
    return [cost/5, b['rew'].sum(0).mean()*1000, agent.lagrg, info['kl']]


def train(seed, smoke=False):
    dest = OUT/f'seed{seed}'
    if not smoke and (dest/'complete.npz').exists():
        return
    agents = [new(arm, seed) for arm in ARMS]
    days, _, env, floor = base.world('raw')
    model = joblib.load(base.ROOT/'e225/feedback.joblib')
    eps = [(d, m) for d in days[:81] for m in range(4)]
    with np.load(base.ROOT/'e232/neutral.npz') as z:
        assert eps == list(zip(z['day'][:len(eps)], z['member'][:len(eps)]))
        refs = z['trace'][:len(eps)]
    day_rng, act_rng = np.random.default_rng(seed), np.random.default_rng(seed+50000)
    samples, logs = [], []
    if not smoke:
        dest.mkdir(exist_ok=True)
    for u in range(1, 2 if smoke else CFG.n_updates+1):
        idx = day_rng.integers(len(eps), size=CFG.n_env)
        samples.append(idx)
        bs, hs = rollout(agents, env, model, floor, [eps[i] for i in idx],
                         act_rng.random((7, CFG.n_env)), [True]*3, refs=refs[idx])
        if smoke:
            np.testing.assert_array_equal(hs[0], hs[1])
            np.testing.assert_array_equal(hs[1], hs[2])
            for b in bs:
                np.testing.assert_allclose(b['logp'], -np.log(4), atol=1e-6)
                np.testing.assert_allclose(np.sum(b['rew'], axis=0)*1000,
                    base.metrics(refs[idx])[:, 0]-base.metrics(hs[0])[:, 0], atol=.002)
            before = [next(a.fixed_encoder.parameters()).detach().clone() for a in agents[1:]]
        logs.append([update(a, b, h, refs[idx], 100000+seed*1000+u) for a, b, h in zip(agents, bs, hs)])
        if smoke:
            assert torch.equal(before[0], next(agents[1].fixed_encoder.parameters()))
            assert not torch.equal(before[1], next(agents[2].fixed_encoder.parameters()))
            print('Three identical initial trajectories, reward, log-prob and encoder update verified.')
            return
        if u in CHECKPOINTS:
            for arm, agent in zip(ARMS, agents):
                agent.save(dest/arm/str(u))
        if u%10 == 0:
            (dest/'progress.txt').write_text(str(u)+'\n')
    np.testing.assert_array_equal(samples, np.load(base.ROOT/f'e251/seed{seed}/complete.npz')['samples'])
    tmp = dest/'complete.part.npz'
    np.savez_compressed(tmp, samples=samples, log=logs)
    tmp.replace(dest/'complete.npz')
    print(seed, 'complete', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare()
    elif sys.argv[1] == 'smoke':
        train(0, True)
    else:
        train(int(sys.argv[1]))
