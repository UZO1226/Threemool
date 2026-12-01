"""Fit signed Park corrections on the early teacher path and deploy each student."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import joblib
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e193'))
import simulate as park

choices = park.choices
root = choices.ROOT
ARMS = ('raw_obs', 'learned', 'random')


class Inputs:
    def __init__(self, agent, seed):
        self.agent = agent
        self.random = deepcopy(agent.encoder).eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20300 + seed)
            for layer in self.random.modules():
                if isinstance(layer, (torch.nn.Linear, torch.nn.LayerNorm)):
                    layer.reset_parameters()

    @torch.no_grad()
    def features(self, obs, proposal, arm):
        x = torch.as_tensor(self.agent.obs_normalizer(obs), dtype=torch.float32)
        common = [x.numpy(), proposal]
        if arm != 'raw_obs':
            enc = self.agent.encoder if arm == 'learned' else self.random
            common.append(enc.zs(x).numpy())
        return np.column_stack(common)


def teacher(env, episodes, policy, path):
    obs = env.reset(episodes)
    states, proposals = [], []
    with np.load(path) as z:
        np.testing.assert_array_equal(z['day'], [d for d, _ in episodes])
        np.testing.assert_array_equal(z['member'], env.member)
        for t in range(env.T):
            states.append(obs.copy())
            air = park.action_to_air(policy.agent.act_det(obs)[:, 0])
            proposals.append(air)
            actual = z['air'][:, t]
            if 'proposed_air' in z:
                np.testing.assert_allclose(air, z['proposed_air'][:, t], rtol=0, atol=.001)
            np.testing.assert_allclose(air[~z['intervened'][:, t]], actual[~z['intervened'][:, t]], rtol=0, atol=.001)
            obs, _, _, done, info = env.step(park.air_to_action(actual))
            np.testing.assert_allclose(info['air'], actual, atol=1e-8, rtol=0)
            np.testing.assert_allclose(env.state[:, 0], z['nh4'][:, t], atol=1e-8, rtol=0)
            np.testing.assert_allclose(env.state[:, 2:].max(1), z['max_do'][:, t], atol=1e-8, rtol=0)
        assert done
        proposal = np.stack(proposals, axis=1)
        return np.stack(states, axis=1), proposal, z['air'] - proposal


def rollout(env, episodes, features, model, arm):
    obs = env.reset(episodes)
    trace = {k: [] for k in ('air', 'nh4', 'max_do')}
    for t in range(env.T):
        proposal = park.action_to_air(features.agent.act_det(obs)[:, 0]) / 9000.
        delta = model.predict(features.features(obs, proposal, arm))
        action = park.air_to_action(np.clip(proposal + delta, 0., 1.) * 9000)
        obs, _, _, done, info = env.step(action)
        for k, v in zip(trace, (info['air'], env.state[:, 0], env.state[:, 2:].max(1))):
            trace[k].append(v.copy())
    assert done
    return dict(day=np.array([d for d, _ in episodes]), member=env.member.copy(),
                **{k: np.stack(v, axis=1) for k,v in trace.items()})


def run(out, seed):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env, _, early, policy, _, _ = choices.load(108, seed)
    features = Inputs(policy.agent, seed)
    dest = out/f's{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    states, air, diff = teacher(env, early, policy, root/f'e201/raw/p108_s{seed}/shield_actor_1000.npz')
    obs = states.reshape(-1, states.shape[-1])
    models = {}
    for arm in ARMS:
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.))
        model.fit(features.features(obs, air.ravel()/9000, arm), diff.ravel()/9000)
        models[arm] = model
    joblib.dump(models, dest/'readouts.joblib')
    _, prep = choices.folds.paths(root/'e139/main', 148)
    splits, days = choices.folds.load_days(prep/'data.pkl')
    dates = splits['val']
    late = choices.old.all_episodes(dates, 5)
    assert len(dates)==40 and max(early)[0]<min(late)[0] and all((days[d]['zone'].sum(1)>1).all() for d in dates)
    for world in ('raw','refit'):
        dynamics = (env.dyn if world=='raw' else
                    choices.trial.fast.FastDynamics(root/'e198/prefix108/surrogate.pkl'))
        later = choices.trial.fast.BatchEnv({d:days[d] for d in dates}, dynamics)
        folder = dest/world
        folder.mkdir(exist_ok=True)
        states, air, diff = teacher(later, late, policy, root/f'e202/{world}/s{seed}/shield.npz')
        obs = states.reshape(-1,states.shape[-1])
        errors = {'zero': abs(diff)}
        for arm, model in models.items():
            predicted = model.predict(features.features(obs, air.ravel()/9000, arm)).reshape(diff.shape)*9000
            errors[arm] = abs(predicted - diff)
            result = rollout(later, late, features, model, arm)
            np.savez_compressed(folder/f'{arm}.npz', **result)
        np.savez_compressed(folder/'teacher.npz', proposed=air, correction=diff, **errors)
        print(seed,world,'done',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('seed', type=int, choices=range(10,15))
    args = parser.parse_args()
    run(args.out,args.seed)
