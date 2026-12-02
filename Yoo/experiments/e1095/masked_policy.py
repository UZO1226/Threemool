"""FCSRL frozen-encoder control with the same action support during rollout and PPO."""
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1093'))
from five_inputs import DROP, KEEP, ROOT, T, UPDATES, evaluation

OUT = ROOT / 'e1095'


class MaskedPolicy(T.FCSRL):
    def policy_input(self, obs):
        # The final column travels with the sample for the PPO minibatch only.
        return super().policy_input(obs[:, :13])

    def dist(self, obs):
        logits = self.pi(self.policy_input(obs))
        blocked = obs[:, 13].bool()
        first = logits[:, 0].masked_fill(blocked, -torch.inf)
        logits = torch.cat((first[:, None], logits[:, 1:]), dim=1)
        dist = torch.distributions.Categorical(logits=logits[:, None, :])
        if self.decisions is not None:
            chosen = dist.probs[:, 0].argmax(-1)
            self.decisions.append(torch.stack((blocked, chosen), dim=-1).cpu().numpy().astype('uint8'))
        return dist


def new(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    agent = MaskedPolicy(13, 4, config=T.CFG, repr_config=T.base.RepresentationConfig(frozen=True))
    with torch.no_grad():
        agent.pi[-1].weight.zero_()
        agent.pi[-1].bias.zero_()
    agent.obs_normalizer.load(json.loads((T.OUT / 'normalizer.json').read_text()))
    agent.decisions = None
    return agent


def rollout(agents, env, *args, **kwargs):
    normalizer = agents[0].obs_normalizer

    def with_mask(raw):
        obs = normalizer(raw)
        obs[:, DROP] = 0
        flag = (env.t > 0) & (env.state[:, 0] > .3)
        return np.column_stack((obs, flag))

    agents[0].obs_normalizer = with_mask
    try:
        return T.rollout(agents, env, *args, **kwargs)
    finally:
        agents[0].obs_normalizer = normalizer


def check_first_batch(agent, buffer, seed):
    ref = T.new('frozen', seed)
    for a, b in zip(ref.fixed_encoder.parameters(), agent.fixed_encoder.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    obs = agent._t(np.stack(buffer['obs']).reshape(-1, 14))
    act = agent._t(np.stack(buffer['act']).reshape(-1, 1))
    saved = agent._t(np.stack(buffer['logp']).ravel())
    order = torch.randperm(len(obs))
    shuffled = obs[order]
    blocked = shuffled[:, 13].bool()
    assert blocked.any() and (~blocked).any() and not obs[:32, 13].any()
    assert not shuffled[:, DROP].any()
    torch.testing.assert_close(agent.policy_input(shuffled), ref.policy_input(shuffled[:, :13]))
    d = agent.dist(shuffled)
    torch.testing.assert_close(d.log_prob(act[order]).sum(-1), saved[order])
    torch.testing.assert_close(d.entropy()[:, 0], torch.where(blocked, np.log(3), np.log(4)))
    assert (d.probs[blocked, 0, 0] == 0).all() and (act[order][blocked] != 0).all()
    agent.pi.zero_grad()
    agent.dist(shuffled[blocked]).log_prob(act[order][blocked]).sum().backward()
    assert agent.pi[-1].bias.grad[0].item() == 0
    agent.pi.zero_grad()


def train(seed, smoke=False):
    dest = OUT / f'seed{seed}'
    if not smoke and (dest / 'complete.npz').is_file():
        return
    agent = new(seed)
    days, _, env, floor = T.base.world('raw')
    evaluation.reuse_identical_predictions(env)
    pairs = [(d, m) for d in days[:81] for m in range(4)]
    model = joblib.load(ROOT / 'e225/feedback.joblib')
    with np.load(ROOT / 'e232/neutral.npz') as z:
        assert pairs == list(zip(z['day'][:324], z['member'][:324]))
        neutral = z['trace'][:324]
    with np.load(ROOT / f'e1093/seed{seed}/complete.npz') as z:
        samples = z['samples']
    assert samples.shape == (240, 32)
    rng = np.random.default_rng(seed + 50000)
    logs = []
    if not smoke:
        dest.mkdir(parents=True, exist_ok=True)
    for u, idx in enumerate(samples, 1):
        buf, trace = rollout([agent], env, model, floor, [pairs[i] for i in idx],
                             rng.random((7, 32)), [True], refs=neutral[idx])
        flag = np.array(buf[0]['obs'])[:, :, 13].astype(bool)
        acts = np.array(buf[0]['act'])[:, :, 0]
        assert not flag[0].any() and not (acts[flag] == 0).any()
        if smoke:
            check_first_batch(agent, buf[0], seed)
        logs.append(T.update(agent, buf[0], trace[0], neutral[idx], 100000 + seed * 1000 + u))
        if smoke:
            print('initialization, shuffled masked logp, entropy, gradient, PPO update passed')
            return
        if u in UPDATES:
            agent.save(dest / str(u))
        if u % 10 == 0:
            (dest / 'progress.txt').write_text(f'{u}\n')
    assert np.isfinite(logs).all()
    tmp = dest / 'complete.part.npz'
    np.savez_compressed(tmp, samples=samples, log=logs, updates=UPDATES, keep=KEEP)
    tmp.replace(dest / 'complete.npz')
    print('complete', seed, flush=True)


if __name__ == '__main__':
    train(int(sys.argv[1]), '--smoke' in sys.argv)
