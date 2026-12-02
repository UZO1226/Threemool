"""Detach one branch of the shared FCSRL representation on the e1108 budget."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1108'))
from budget import CONDITIONS, OUT as PRIOR, SOURCE, T, scores, targets

OUT = SOURCE.parent / 'e1109'
STEPS = 2880
ARMS = ('head', 'dynamics', 'feasibility', 'both')


def configure(agent, arm):
    if arm == 'head':
        for module in (agent.encoder, agent.proj_layer, agent.post_proj):
            module.requires_grad_(False)
    elif arm in ('dynamics', 'feasibility'):
        blocked = agent.feasi_head if arm == 'dynamics' else agent.proj_layer
        # The target projection in train_encoder is already inside no_grad.
        def detach_input(module, inputs):
            return (inputs[0].detach(),)
        blocked.register_forward_pre_hook(detach_input)
    elif arm != 'both':
        raise ValueError(arm)


def inputs(agent, state, actions, value):
    def norm(x):
        return np.asarray(agent.obs_normalizer(x.reshape(-1, 13)), dtype='float32')
    return dict(obs=norm(state[:, :, :7]), obs_next=norm(state[:, :, 1:]),
                act_exec=actions, feasi=targets(value, 'prefix').astype('float32'))


def run(seed, smoke=False):
    with np.load(SOURCE / 'train.npz') as z:
        state, value = z['state'], z['value']
        actions = np.eye(4, dtype='float32')[z['action'].ravel()]
    batches = np.random.default_rng(110700+seed).integers(len(actions), size=(STEPS,128))
    observations = {}
    for c in CONDITIONS:
        with np.load(SOURCE / f'{c}.npz') as z:
            observations[c] = z['state']
    dest = OUT / f'seed{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    gradients = {}
    for arm in ARMS if smoke else ('dynamics','feasibility'):
        final = dest / f'{arm}.npz'
        if not smoke and final.exists():
            continue
        agent = T.new('full', seed)
        configure(agent, arm)
        buf = inputs(agent, state, actions, value)
        losses = []
        for idx in batches[:1] if smoke else batches:
            info = agent.update_aux(buf, torch.from_numpy(idx))
            agent.finish_update()
            losses.append([info['encoder_dynamics'], info['encoder_pred_feasi']])
        if smoke:
            def grad(mod):
                return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                                  for p in mod.parameters()])
            gradients[arm] = (grad(agent.encoder), grad(agent.feasi_head))
            continue
        predictions = {c: scores(agent, x) for c,x in observations.items()}
        assert np.isfinite(losses).all() and all(np.isfinite(a).all() for a in predictions.values())
        tmp = dest / f'{arm}.part.npz'
        np.savez_compressed(tmp, **predictions, losses=losses, steps=STEPS)
        tmp.replace(final)
        print(seed, arm, flush=True)
    if smoke:
        h,d,f,b = (gradients[a][0] for a in ARMS)
        assert h.norm()==0 and d.norm()>0 and f.norm()>0
        torch.testing.assert_close(d+f, b, rtol=1e-5, atol=2e-7)
        for arm in ARMS:
            torch.testing.assert_close(gradients[arm][1], gradients['both'][1], atol=0, rtol=0)
        print('Encoder gradient norms', [float(g.norm()) for g in (h,d,f,b)],
              'maximum additivity error', float((d+f-b).abs().max()), flush=True)


if __name__ == '__main__':
    run(0, smoke=True) if sys.argv[1]=='smoke' else run(int(sys.argv[1]))
