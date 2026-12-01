"""Apply the frozen prefix-108 models to the next development period."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e193'))
import simulate as park

choices = park.choices
root = choices.ROOT


def rollout(env, policy, episodes, scale, guard):
    obs = env.reset(episodes)
    trace = {name: [] for name in ('air', 'nh4', 'max_do', 'intervened')}
    for _ in range(env.T):
        action = choices.old.scale(policy.agent.act_det(obs)[:, 0], scale)
        used = np.zeros(len(obs), dtype=bool)
        if guard is not None:
            action, used = guard(obs, action, env)
        obs, _, _, done, info = env.step(action)
        for key, val in zip(trace, (info['air'], env.state[:, 0], env.state[:, 2:].max(1), used)):
            trace[key].append(val.copy())
    assert done
    return dict(day=np.array([d for d, _ in episodes]), member=env.member.copy(),
                **{k: np.stack(v, axis=1) for k, v in trace.items()})


def run(out, seed, world, replay):
    scale = json.loads((out/'selection.json').read_text())['scale']
    assert scale is not None
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env, _, early, policy, _, _ = choices.load(108, seed)
    _, prep = choices.folds.paths(root/'e139/main', 108)
    guard_dyn = choices.trial.fast.Dynamics(prep/'surrogate.pkl')
    for member in guard_dyn.models:
        member[:] = [park.LeafTable(m) for m in member]
    _, late_prep = choices.folds.paths(root/'e139/main', 148)
    splits, days = choices.folds.load_days(late_prep/'data.pkl')
    late = choices.old.all_episodes(splits['val'], 5)
    assert len(set(d for d, _ in late)) == 40 and max(early)[0] < min(late)[0]
    episodes = early if replay else late
    if not replay:
        env = choices.trial.fast.BatchEnv({d: days[d] for d in splits['val']}, env.dyn)
    if world == 'refit':
        env.dyn = choices.trial.fast.FastDynamics(root/'e198/prefix108/surrogate.pkl')
    dest = out/world/f's{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    arms = [('native', 1000, False), ('shield', 1000, True), ('selected', scale, True)]
    for label, value, shielded in arms:
        path = dest/f'{label}.npz'
        if not replay and path.exists():
            continue
        data = rollout(env, policy, episodes, value, park.brake(guard_dyn) if shielded else None)
        if replay:
            name = f'shield_actor_{value}' if shielded else 'actor_1000'
            exp = 'e201' if shielded else 'e199'
            with np.load(root/exp/world/f'p108_s{seed}'/f'{name}.npz') as orig:
                for key in orig.files:
                    if key in data:
                        np.testing.assert_array_equal(data[key], orig[key])
        else:
            temp = path.with_suffix('.part.npz')
            np.savez_compressed(temp, **data)
            temp.replace(path)
        print(seed, world, label, 'early replay OK' if replay else path, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('seed', type=int, choices=range(10, 15))
    p.add_argument('world', choices=('raw', 'refit'))
    p.add_argument('--replay', action='store_true')
    args = p.parse_args()
    run(args.out, args.seed, args.world, args.replay)
