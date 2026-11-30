"""e30/train.py at ebe1756, with 13 observation slots for e174."""
import numpy as np
import torch
from ppo_lag import gae
from ppo_fcsrl import PPOFCSRLAgent, RepresentationConfig, feasibility_targets


def collect(agent, c, env, days, rng):
    T, N = c.horizon, c.n_env
    assert T % env.T == 0
    member = int(rng.integers(env.dyn.n_members))
    b = {k: np.zeros((T, N), np.float32) for k in
         ('logp', 'rew', 'cost', 'vr', 'vc', 'nvr', 'nvc', 'end', 'terminated', 'next_feasi')}
    for k in ('obs', 'obs_next'):
        b[k] = np.zeros((T, N, 13), np.float32)
    for k in ('act', 'act_exec'):
        b[k] = np.zeros((T, N, 1), np.float32)
    def reset():
        return env.reset([(days[i], member) for i in rng.integers(len(days), size=N)])
    obs = reset()
    for t in range(T):
        on = agent.obs_normalizer(obs)
        with torch.no_grad():
            ot = agent._t(on)
            dist = agent.dist(ot)
            action = dist.sample()
            b['logp'][t] = dist.log_prob(action).sum(-1).numpy()
            vr, vc = agent.values(ot)
            b['vr'][t], b['vc'][t] = vr.numpy(), vc.numpy()
        b['obs'][t], b['act'][t] = on, action.numpy()
        b['act_exec'][t] = np.clip(b['act'][t], -1, 1)
        nxt, reward, cost, trunc, info = env.step(b['act_exec'][t, :, 0])
        b['rew'][t], b['cost'][t], b['end'][t] = reward, cost, float(trunc)
        no = agent.obs_normalizer(nxt)
        b['obs_next'][t] = no
        with torch.no_grad():
            vr, vc = agent.values(agent._t(no))
            b['nvr'][t], b['nvc'][t] = vr.numpy(), vc.numpy()
            if isinstance(agent, PPOFCSRLAgent):
                b['next_feasi'][t] = agent.next_feasibility(no)
        # Terminal observation is bootstrapped before reset; no next-day values leak into it.
        obs = reset() if trunc and t + 1 < T else nxt
    b['adv_r'], b['ret_r'] = gae(b['rew'], b['vr'], b['nvr'], b['end'], c.gamma, c.gae_lambda)
    b['adv_c'], b['ret_c'] = gae(b['cost'], b['vc'], b['nvc'], b['end'], c.gamma, c.gae_lambda)
    b['feasi'] = feasibility_targets(b['cost'], b['next_feasi'], b['end'], b['terminated'],
                                     RepresentationConfig().feasibility_discount)
    diag = {'member': member, 'daily_cost_mean': float(b['cost'].reshape(-1, env.T, N).sum(1).mean()),
            'raw_action_clip_percent': float((abs(b['act']) > 1).mean() * 100),
            'reward_mean': float(b['rew'].mean())}
    return {k: v.reshape(T*N, *v.shape[2:]) for k, v in b.items()}, diag
