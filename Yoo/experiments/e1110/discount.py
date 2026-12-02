"""Shorten the feasibility horizon while preserving signed cost allocation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e1109'))
from loss_paths import CONDITIONS, OUT as ROUTING, PRIOR, SOURCE, STEPS, T, configure, inputs, scores, targets

OUT = SOURCE.parent/'e1110'


def discounted(value, gamma):
    increments = np.diff(value, axis=-1).reshape(-1, 7).T
    end = np.zeros_like(increments)
    end[-1] = 1
    return T.base.feasibility_targets(increments, np.zeros_like(end), end, end, gamma).T


def audit_targets():
    with np.load(SOURCE/'train.npz') as z:
        value = z['value']
    increments = np.diff(value, axis=-1).reshape(-1, 7)
    agent = T.new('full', 0)
    rows = []
    for gamma in (.9, .5):
        y = discounted(value, gamma)
        if gamma == .9:
            np.testing.assert_array_equal(y.ravel(), targets(value, 'prefix'))
        for j in range(7):
            future = increments[:, j:]*gamma**np.arange(7-j)
            np.testing.assert_allclose(y[:,j], np.maximum(0, future.max(1)), atol=1e-12)
            trans = np.log1p(y[:,j])
            rows.append(dict(gamma=gamma, stage=j, share_equal=np.isclose(y[:,j],increments[:,j]).mean(),
                             rho=spearmanr(y[:,j],increments[:,j]).statistic,
                             outside=((trans<agent.bucket_low)|(trans>agent.bucket_high)).mean()))
    pd.DataFrame(rows).to_csv(HERE/'targets.csv', index=False)


def run(seed, replay=False):
    with np.load(SOURCE/'train.npz') as z:
        state, value = z['state'], z['value']
        actions = np.eye(4, dtype='float32')[z['action'].ravel()]
    evaluation = {}
    for c in CONDITIONS:
        with np.load(SOURCE/f'{c}.npz') as z:
            evaluation[c] = z['state']
    batches = np.random.default_rng(110700+seed).integers(len(actions), size=(STEPS,128))
    dest = OUT/f'seed{seed}'
    dest.mkdir(exist_ok=True, parents=True)
    for arm in ('feasibility',) if replay else ('head','feasibility'):
        final = dest/f'{arm}.npz'
        if not replay and final.exists():
            continue
        agent = T.new('full',seed)
        configure(agent,arm)
        buf = inputs(agent,state,actions,value)
        buf['feasi'] = discounted(value, .9 if replay else .5).astype('float32').ravel()
        losses = []
        for idx in batches:
            info = agent.update_aux(buf,torch.from_numpy(idx))
            agent.finish_update()
            losses.append(info['encoder_pred_feasi'])
        preds = {c:scores(agent,x) for c,x in evaluation.items()}
        assert all(np.isfinite(a).all() for a in [losses,*preds.values()])
        if replay:
            with np.load(ROUTING/f'seed{seed}/feasibility.npz') as z:
                for c in CONDITIONS:
                    np.testing.assert_array_equal(preds[c],z[c])
                np.testing.assert_array_equal(losses,z['losses'][:,1])
            print('0.9 seed 0 replay exactly matches scores and loss history.', flush=True)
        else:
            tmp = dest/f'{arm}.part.npz'
            np.savez_compressed(tmp,**preds,losses=losses,steps=STEPS,gamma=.5)
            tmp.replace(final)
            print(seed,arm,flush=True)


if __name__ == '__main__':
    if sys.argv[1]=='targets':
        audit_targets()
    elif sys.argv[1]=='replay':
        run(0,replay=True)
    else:
        run(int(sys.argv[1]))
