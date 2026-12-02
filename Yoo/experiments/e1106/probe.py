"""Read the state and action feasibility predictions of saved categorical controllers."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1093'))
from five_inputs import ROOT, T
from fcsrl.utils import DiscDist

OUT = ROOT/'e1106'
ARMS = ('full', 'frozen')
CONDITIONS = ('held', 'dev_raw', 'dev_refit')
PATHS = ('neutral', 'full')


def load_condition(condition, path):
    split = 'train' if condition == 'held' else 'dev'
    fit = 'refit' if condition == 'dev_refit' else 'raw'
    with np.load(ROOT/'e1103/A_0.npz') as z:
        days = z['day'][:27] if split == 'train' else z['day'][27:]
    with np.load(ROOT/f'e241/{fit}_{split}_{path}.npz') as z:
        pick = np.flatnonzero(np.isin(z['day'], days))
        np.testing.assert_array_equal(z['day'][pick],np.repeat(days,5))
        np.testing.assert_array_equal(z['member'][pick],np.tile(np.arange(5),27))
        obs, branch, main = z['obs'][pick], z['branches'][pick], z['main'][pick]
    assert obs.shape == (135,7,13) and branch.shape == (135,7,2,12,2)
    np.testing.assert_allclose(obs[:,1:,0],main[:,11:72:12,1],atol=2e-6,rtol=0)
    if path == 'neutral':
        np.testing.assert_allclose(branch[:,:,0,:,1].reshape(135,84),main[:,:84,1],atol=1e-8,rtol=0)
    costs = branch[...,1].mean(-1)
    return days,obs,costs[:,:,1]-costs[:,:,0]


@torch.no_grad()
def score(agent, obs):
    x = agent._t(agent.obs_normalizer(obs.reshape(-1,13)).astype('float32'))
    buckets = (agent.bucket_low,agent.bucket_high,agent.n_buckets)
    def read(z):
        return DiscDist(agent.feasi_head(z).unsqueeze(0),*buckets).mean().reshape(-1)
    state = read(agent.fixed_encoder.zs(x))
    np.testing.assert_allclose(state.numpy(),agent.next_feasibility(x),atol=1e-6)
    zs = agent.encoder.zs(x)
    eye = torch.eye(4)
    acts = eye[:2].repeat(len(x),1)
    pred = read(agent.encoder.zsa(zs.repeat_interleave(2,dim=0),acts)).reshape(-1,2)
    for i in [0,1]:
        separate = read(agent.encoder.zsa(zs[:16],eye[i].expand(16,-1)))
        torch.testing.assert_close(separate,pred[:16,i],atol=2e-5,rtol=1e-5)
    return torch.column_stack((state,pred)).numpy().reshape(135,7,3)


def main():
    OUT.mkdir(exist_ok=True)
    np.testing.assert_array_equal(T.p.LEVELS[:2],[[.9,.9],[1.,1.]])
    conditions = {(c,p):load_condition(c,p) for c in CONDITIONS for p in PATHS}
    predictions = {k:[] for k in conditions}
    for arm in ARMS:
        for seed in range(16):
            agent = T.new(arm,seed)
            agent.load(ROOT/f'e252/seed{seed}/{arm}/240')
            for key,(_,obs,_) in conditions.items():
                predictions[key].append(score(agent,obs))
    for (condition,path),(days,obs,delta) in conditions.items():
        scores = np.stack(predictions[condition,path]).reshape(2,16,135,7,3)
        assert np.isfinite(scores).all() and np.isfinite(delta).all()
        dest = OUT/f'{condition}_{path}.npz'
        tmp = dest.with_suffix('.part.npz')
        np.savez_compressed(tmp,score=scores,nh=obs[...,0],delta=delta,day=days,
                            member=np.arange(5),arm=ARMS,seed=np.arange(16),
                            channel=['state','reduce','neutral'])
        tmp.replace(dest)
    print('Six common-state arrays complete, 32 checkpoints.',flush=True)


if __name__=='__main__':
    main()
