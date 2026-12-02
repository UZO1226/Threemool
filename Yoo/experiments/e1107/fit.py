"""Paired FCSRL auxiliary fits with two timings of the same signed daily cost."""
import sys

import numpy as np
import torch
from data import CONDITIONS, OUT, T
from fcsrl.utils import DiscDist

MODES=('initial','terminal_head','terminal_full','prefix_head','prefix_full')


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


def targets(value, timing):
    cost=np.diff(value,axis=-1) if timing=='prefix' else np.zeros_like(value[...,:-1])
    if timing=='terminal':cost[...,-1]=value[...,-1]-value[...,0]
    cost=cost.reshape(-1,7).T
    end=np.zeros_like(cost)
    end[-1]=1
    return T.base.feasibility_targets(cost,np.zeros_like(cost),end,end,.9).T.reshape(-1)


@torch.no_grad()
def scores(agent,x):
    norm=tensor(agent.obs_normalizer(x.reshape(-1,13)))
    zs=agent.encoder.zs(norm)
    preds=[]
    for action in (0,1):
        a=torch.eye(4)[action].expand(len(zs),-1)
        logits=agent.feasi_head(agent.encoder.zsa(zs,a)).unsqueeze(0)
        preds.append(DiscDist(logits,agent.bucket_low,agent.bucket_high,agent.n_buckets).mean().numpy().reshape(x.shape[:2]))
    return np.stack(preds,axis=-1)


def fit(seed):
    dest=OUT/f'seed{seed}'
    dest.mkdir(exist_ok=True)
    if (dest/'scores.npz').exists():
        return
    with np.load(OUT/'train.npz') as z:
        state=z['state'];values=z['value']
        actions=np.eye(4,dtype='float32')[z['action'].reshape(-1)]
    ends={}
    for c in CONDITIONS:
        with np.load(OUT/f'{c}.npz') as z:ends[c]=z['state']
    rng=np.random.default_rng(110700+seed)
    batches=rng.integers(len(actions),size=(240,128))
    output={c:[] for c in CONDITIONS}
    for mode in MODES:
        agent=T.new('full',seed)
        heads={k:v.clone() for k,v in agent.feasi_head.state_dict().items()}
        enc={k:v.clone() for k,v in agent.encoder.state_dict().items()}
        if mode!='initial':
            timing,update=mode.split('_')
            if update=='head':
                for module in [agent.encoder,agent.proj_layer,agent.post_proj]:
                    module.requires_grad_(False)
            def normalize(x):
                return np.asarray(agent.obs_normalizer(x.reshape(-1,13)),dtype='float32')
            buf=dict(obs=normalize(state[:,:,:7]),obs_next=normalize(state[:,:,1:]),
                     act_exec=actions,feasi=targets(values,timing).astype('float32'))
            losses=[]
            for idx in batches:
                info=agent.update_aux(buf,torch.from_numpy(idx))
                agent.finish_update()
                losses.append([info['encoder_dynamics'],info['encoder_pred_feasi']])
            assert np.isfinite(losses).all()
            assert any(not torch.equal(v,heads[k]) for k,v in agent.feasi_head.state_dict().items())
            changed=any(not torch.equal(v,enc[k]) for k,v in agent.encoder.state_dict().items())
            assert changed==(update=='full')
            np.save(dest/f'{mode}_loss.npy',losses)
        torch.save({name:getattr(agent,name).state_dict() for name in ('encoder','feasi_head')},dest/f'{mode}.pt')
        for c,x in ends.items():output[c].append(scores(agent,x))
    assert all(np.isfinite(v).all() for v in output.values())
    tmp=dest/'scores.part.npz'
    np.savez_compressed(tmp,**output,modes=MODES,batches=batches)
    tmp.replace(dest/'scores.npz')
    print('seed',seed,'complete',flush=True)


if __name__=='__main__':
    fit(int(sys.argv[1]))
