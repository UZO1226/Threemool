"""Evaluate a single optimizer trajectory at three fixed training budgets."""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e1109'))
from loss_paths import CONDITIONS, OUT as ROUTING, PRIOR, SOURCE, T, configure, inputs, scores

OUT = SOURCE.parent/'e1111'
CHECKPOINTS = (2880,5760,11520)
ARMS = ('head','feasibility')


def fit(seed, arm):
    dest = OUT/f'seed{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    final = dest/f'{arm}.npz'
    if final.exists():
        return
    with np.load(SOURCE/'train.npz') as z:
        state,value = z['state'],z['value']
        actions = np.eye(4,dtype='float32')[z['action'].ravel()]
    evaluation = {}
    for c in CONDITIONS:
        with np.load(SOURCE/f'{c}.npz') as z:
            evaluation[c] = z['state']
    agent = T.new('full',seed)
    configure(agent,arm)
    buf = inputs(agent,state,actions,value)
    batches = np.random.default_rng(110700+seed).integers(len(actions),size=(CHECKPOINTS[-1],128))
    losses = []
    pred = {c:[] for c in CONDITIONS}
    for step,idx in enumerate(batches,1):
        info = agent.update_aux(buf,torch.from_numpy(idx))
        agent.finish_update()
        losses.append(info['encoder_pred_feasi'])
        if step not in CHECKPOINTS:
            continue
        for c,x in evaluation.items():
            pred[c].append(scores(agent,x))
        if step==CHECKPOINTS[0]:
            old = PRIOR/f'seed{seed}/prefix_head.npz' if arm=='head' else ROUTING/f'seed{seed}/feasibility.npz'
            with np.load(old) as z:
                for c in CONDITIONS:
                    np.testing.assert_array_equal(pred[c][-1],z[c][-1] if arm=='head' else z[c])
                np.testing.assert_array_equal(losses,z['losses'] if arm=='head' else z['losses'][:,1])
        # These two modules and the e252 normalizer reproduce the forward score.
        weights = dest/f'{arm}_{step}.pt'
        tmp = weights.with_suffix('.part.pt')
        torch.save({k:getattr(agent,k).state_dict() for k in ('encoder','feasi_head')},tmp)
        tmp.replace(weights)
        print(seed,arm,step,flush=True)
    assert np.isfinite(losses).all() and all(np.isfinite(v).all() for v in pred.values())
    tmp = dest/f'{arm}.part.npz'
    np.savez_compressed(tmp,steps=CHECKPOINTS,losses=losses,**pred)
    tmp.replace(final)


if __name__=='__main__':
    seed,arm_index = divmod(int(sys.argv[1]),len(ARMS))
    fit(seed,ARMS[arm_index])
