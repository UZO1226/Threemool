"""Train frozen-encoder policies with a terminal NH4 cost on registered dates."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
previous = HERE.parent/'e252'
sys.path.insert(0, str(previous))
spec = importlib.util.spec_from_file_location('e252_scoring', previous/'evaluate.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)
T = evaluation.experiment
ROOT = T.base.ROOT
OUT = ROOT/'e254'
ARMS = ('low', 'random', 'high')


def prepare():
    days, _, env, _ = T.base.world('raw')
    days = days[:81]
    assert days == sorted(set(days)) and len(days) == 81
    flow = np.array([env.day_data[d]['exo'][:, 0].mean() for d in days])
    assert np.isfinite(flow).all()
    order = np.lexsort((days, flow))
    arms = dict(low=order[:27], random=np.random.default_rng(254).choice(81, 27, replace=False),
                high=order[-27:])
    groups = {a: sorted(days[i] for i in ids) for a, ids in arms.items()}
    assert all(len(set(g)) == 27 for g in groups.values())
    assert set(groups['low']).isdisjoint(groups['high'])
    record = dict(days=days, flow=flow.tolist(), groups=groups)
    OUT.mkdir(exist_ok=True)
    path = OUT/'groups.json'
    if path.exists():
        assert json.loads(path.read_text()) == record
    path.write_text(json.dumps(record, indent=2)+'\n')


def update(agent, b, trace, refs, mask, rng_seed):
    """Keep PPO return and advantage calculations identical to e252."""
    nh = (trace[:, :, 1]-refs[:, :, 1]).mean(1)
    b['cost'][-1] = 5*nh*mask
    b = {k: np.asarray(v, dtype='float32') for k, v in b.items()}
    end = np.zeros_like(b['cost'])
    end[-1] = 1
    for s, rew, val in [('r','rew','vr'), ('c','cost','vc')]:
        following = np.concatenate([b[val][1:], np.zeros_like(b[val][:1])])
        b['adv_'+s], b['ret_'+s] = T.base.gae(b[rew], b[val], following, end, 1., .95)
    b['feasi'] = T.base.feasibility_targets(b['cost'], np.zeros_like(end), end, end, .9)
    torch.manual_seed(rng_seed)
    info = agent.update({k: v.reshape(-1, *v.shape[2:]) for k, v in b.items()})
    cost = b['cost'][-1].mean().item()
    agent.pid.update(cost, agent.config.cost_limit)
    agent.lagrg = agent.pid.get_lagrg()
    assert np.isfinite(list(info.values())).all()
    return [cost/5, b['rew'].sum(0).mean()*1000, agent.lagrg, info['kl'], nh.mean(), mask.sum()]


def train(seed, smoke=False):
    dest = OUT/f'seed{seed}'
    if not smoke and (dest/'complete.npz').exists():
        return
    cfg = T.CFG
    record = json.loads((OUT/'groups.json').read_text())
    days, _, env, floor = T.base.world('raw')
    evaluation.reuse_identical_predictions(env)
    assert record['days'] == days[:81]
    eps = [(d,m) for d in days[:81] for m in range(4)]
    masks = np.stack([np.isin([d for d,_ in eps], record['groups'][arm]) for arm in ARMS])
    assert (masks.sum(1) == 108).all()
    agents = [T.new('frozen', seed) for _ in ARMS]
    for agent in agents:
        agent.config = replace(cfg, cost_limit=cfg.cost_limit/3)
    model = joblib.load(ROOT/'e225/feedback.joblib')
    with np.load(ROOT/'e232/neutral.npz') as z:
        assert eps == list(zip(z['day'][:324],z['member'][:324]))
        refs = z['trace'][:324]
    archived = np.load(T.OUT/f'seed{seed}/complete.npz')
    act_rng = np.random.default_rng(seed+50000)
    if not smoke:
        dest.mkdir(exist_ok=True)
    logs = []
    for u, idx in enumerate(archived['samples'], 1):
        buffers, traces = T.rollout(agents, env, model, floor, [eps[i] for i in idx],
                       act_rng.random((7,cfg.n_env)), [True]*3, refs=refs[idx])
        rng_seed = 100000+seed*1000+u
        if smoke:
            np.testing.assert_array_equal(traces[0], traces[1])
            np.testing.assert_array_equal(traces[1], traces[2])
            control = T.new('frozen', seed)
            outcome = update(control, dict(buffers[0], cost=list(buffers[0]['cost'])),
                             traces[0], refs[idx], np.ones(len(idx),bool), rng_seed)
            np.testing.assert_allclose(outcome[:4], archived['log'][0,1], atol=1e-7, rtol=0)
        logs.append([update(agent, b, h, refs[idx], mask[idx], rng_seed)
                     for agent,b,h,mask in zip(agents,buffers,traces,masks)])
        if smoke:
            raw = (traces[0,:,:,1]-refs[idx,:,1]).mean(1)
            np.testing.assert_allclose(np.asarray(logs)[0,:,0], (masks[:,idx]*raw).mean(1), atol=1e-7)
            print('Baseline first update, common actions and signed conditional cost verified.')
            return
        if u%20 == 0:
            (dest/'progress.txt').write_text(str(u)+'\n')
    assert len(logs)==240 and np.isfinite(logs).all()
    for arm,agent in zip(ARMS,agents):
        agent.save(dest/arm/'240')
    tmp = dest/'complete.part.npz'
    np.savez_compressed(tmp, samples=archived['samples'], log=logs)
    tmp.replace(dest/'complete.npz')
    print(seed, 'complete', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare()
    elif sys.argv[1] == 'smoke':
        train(0, True)
    else:
        train(int(sys.argv[1]))
