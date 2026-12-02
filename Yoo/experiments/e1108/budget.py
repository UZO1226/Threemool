"""Paired checkpoints from the same e1107 auxiliary optimizer trajectory."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1107'))
from fit import CONDITIONS, MODES, OUT as SOURCE, T, scores, targets

OUT = SOURCE.parent / 'e1108'
CHECKS = (240, 2400, 2880)


def fit(seed):
    dest = OUT / f'seed{seed}'
    dest.mkdir(exist_ok=True, parents=True)
    with np.load(SOURCE / 'train.npz') as train:
        state, value = train['state'], train['value']
        actions = np.eye(4, dtype='float32')[train['action'].ravel()]
    evaluation = {}
    for condition in CONDITIONS:
        with np.load(SOURCE / f'{condition}.npz') as z:
            evaluation[condition] = z['state']
    batches = np.random.default_rng(110700 + seed).integers(len(actions), size=(max(CHECKS), 128))
    for mode_index, mode in enumerate(MODES[1:], 1):
        final = dest / f'{mode}.npz'
        if final.exists():
            continue
        timing, update = mode.split('_')
        agent = T.new('full', seed)
        if update == 'head':
            for module in (agent.encoder, agent.proj_layer, agent.post_proj):
                module.requires_grad_(False)

        def normalize(x):
            return np.asarray(agent.obs_normalizer(x.reshape(-1, 13)), dtype='float32')

        buf = dict(obs=normalize(state[:, :, :7]), obs_next=normalize(state[:, :, 1:]),
                   act_exec=actions, feasi=targets(value, timing).astype('float32'))
        predictions = {c: [] for c in CONDITIONS}
        losses = []
        for step, batch in enumerate(batches, 1):
            metric = agent.update_aux(buf, torch.from_numpy(batch))
            agent.finish_update()
            losses.append(metric['encoder_pred_feasi'])
            if step in CHECKS:
                for c, x in evaluation.items():
                    prediction = scores(agent, x)
                    if step == 240 and seed < 16:
                        with np.load(SOURCE / f'seed{seed}/scores.npz') as prior:
                            np.testing.assert_array_equal(prediction, prior[c][mode_index])
                    predictions[c].append(prediction)
        assert np.isfinite(losses).all() and all(np.isfinite(p).all() for p in predictions.values())
        tmp = dest / f'{mode}.part.npz'
        np.savez_compressed(tmp, **predictions, losses=losses, steps=CHECKS)
        tmp.replace(final)
        print(seed, mode, flush=True)


if __name__ == '__main__':
    fit(int(sys.argv[1]))
