"""Train the e252 policies on the three observable e251 categories."""
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e254'))
from flow_cost import T, ROOT, evaluation

OUT = ROOT/'e1092'
ARMS = ('frozen', 'full')
EYE = np.eye(13, dtype=np.float32)[:3]


def encode(raw, first):
    category = np.where(raw[:,0] <= .3, 0, 1 if first else 2)
    return EYE[category]


def category_rollout(agents, env, *args, **kwargs):
    # e252 calls its first agent's preprocessor for the entire batch,
    # at the current and following decision. The simulator keeps raw state.
    original = agents[0].obs_normalizer
    agents[0].obs_normalizer = lambda observations: encode(observations, env.t == 0)
    try:
        return T.rollout(agents, env, *args, **kwargs)
    finally:
        agents[0].obs_normalizer = original


def rule(agent):
    with torch.no_grad():
        actions = agent.dist(agent._t(EYE)).probs[:,0].argmax(1).numpy()
    return ''.join(map(str,actions))


def train(seed, smoke=False):
    dest = OUT/f'seed{seed}'
    if not smoke and (dest/'complete.npz').exists():
        return
    agents = [T.new(arm, seed) for arm in ARMS]
    tr, _, env, floor = T.base.world('raw')
    evaluation.reuse_identical_predictions(env)
    model = joblib.load(ROOT/'e225/feedback.joblib')
    eps = [(d,m) for d in tr[:81] for m in range(4)]
    with np.load(ROOT/'e232/neutral.npz') as z:
        assert eps==list(zip(z['day'][:324],z['member'][:324]))
        refs = z['trace'][:324]
    with np.load(T.OUT/f'seed{seed}/complete.npz') as z:
        samples = z['samples']
    assert samples.shape==(240,32)
    act_rng = np.random.default_rng(50000+seed)
    initial = [p.detach().clone() for p in agents[0].fixed_encoder.parameters()]
    assert all(torch.equal(x,y) for x,y in zip(initial,agents[1].fixed_encoder.parameters()))
    logs, policies = [], []
    if not smoke:
        dest.mkdir(exist_ok=True,parents=True)
    for update,ids in enumerate(samples,1):
        bs,hs = category_rollout(agents,env,model,floor,[eps[i] for i in ids],
                    act_rng.random((7,32)),[True,True],refs=refs[ids])
        if update==1:
            np.testing.assert_array_equal(hs[0],hs[1])
            for b in bs:
                inputs, following = np.array(b['obs']),np.array(b['obs_next'])
                assert np.isin(inputs,[0,1]).all() and (inputs.sum(-1)==1).all()
                assert not inputs[:,:,3:].any() and not inputs[1:,:,1].any()
                np.testing.assert_array_equal(following[:-1],inputs[1:])
                np.testing.assert_allclose(b['logp'],-np.log(4),atol=1e-6)
        logs.append([T.update(a,b,h,refs[ids],100000+seed*1000+update)
                     for a,b,h in zip(agents,bs,hs)])
        if update==1:
            for a,changed in zip(agents,[False,True]):
                assert any(not torch.equal(x,y) for x,y in zip(initial,a.fixed_encoder.parameters())) == changed
        if smoke:
            print('common trajectory, current/next categories, encoder update verified')
            return
        if update%20==0:
            policies.append([rule(a) for a in agents])
            (dest/'progress.txt').write_text(str(update)+'\n')
    assert np.isfinite(logs).all()
    for arm,agent in zip(ARMS,agents):
        agent.save(dest/arm/'240')
        (dest/arm/'240/input.json').write_text(json.dumps(dict(encoding='e251-category-in-13',threshold=.3))+'\n')
    tmp = dest/'complete.part.npz'
    np.savez_compressed(tmp,log=logs,samples=samples,codes=policies,arm=ARMS)
    tmp.replace(dest/'complete.npz')
    print('trained',seed,policies[-1],flush=True)


if __name__=='__main__':
    train(int(sys.argv[1]),'--smoke' in sys.argv)
