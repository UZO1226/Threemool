"""e252 frozen encoder with five normalized observations at training and execution."""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e254'))
from flow_cost import T, ROOT, evaluation

OUT=ROOT/'e1093'
KEEP=[0,7,8,11,12]
DROP=[i for i in range(13) if i not in KEEP]
UPDATES=(180,200,220,240)


def rollout(agents,env,*args,**kwargs):
    norm=agents[0].obs_normalizer
    def masked(raw):
        x=norm(raw)
        x[:,DROP]=0
        return x
    agents[0].obs_normalizer=masked
    try:
        return T.rollout(agents,env,*args,**kwargs)
    finally:
        agents[0].obs_normalizer=norm


def train(seed,smoke=False):
    dest=OUT/f'seed{seed}'
    if not smoke and (dest/'complete.npz').exists():
        return
    agent=T.new('frozen',seed)
    tr,_,env,floor=T.base.world('raw')
    evaluation.reuse_identical_predictions(env)
    eps=[(d,m) for d in tr[:81] for m in range(4)]
    model=joblib.load(ROOT/'e225/feedback.joblib')
    with np.load(ROOT/'e232/neutral.npz') as z:
        assert eps==list(zip(z['day'][:324],z['member'][:324]))
        refs=z['trace'][:324]
    with np.load(T.OUT/f'seed{seed}/complete.npz') as z:
        samples=z['samples']
    assert samples.shape==(240,32)
    start=[p.detach().clone() for p in agent.fixed_encoder.parameters()]
    action_rng=np.random.default_rng(seed+50000)
    logs=[]
    if not smoke:dest.mkdir(parents=True,exist_ok=True)
    for u,idx in enumerate(samples,1):
        dates=[eps[i] for i in idx]
        uniform=action_rng.random((7,32))
        b,h=rollout([agent],env,model,floor,dates,uniform,[True],refs=refs[idx])
        if smoke:
            control=T.new('frozen',seed)
            old,trace=T.rollout([control],env,model,floor,dates,uniform,[True],refs=refs[idx])
            np.testing.assert_array_equal(h,trace)
            for k in ('obs','obs_next'):
                new,base=np.array(b[0][k]),np.array(old[0][k])
                np.testing.assert_array_equal(new[...,KEEP],base[...,KEEP])
                assert not new[...,DROP].any()
            np.testing.assert_array_equal(b[0]['obs_next'][:-1],b[0]['obs'][1:])
        logs.append(T.update(agent,b[0],h[0],refs[idx],100000+1000*seed+u))
        if smoke:
            assert all(torch.equal(p,q) for p,q in zip(start,agent.fixed_encoder.parameters()))
            print('Current and next input masks, initial trajectory, and frozen representation verified.')
            return
        if u in UPDATES:
            agent.save(dest/str(u))
            (dest/str(u)/'input.json').write_text(json.dumps({'normalized_columns':KEEP})+'\n')
        if u%20==0:(dest/'progress.txt').write_text(str(u)+'\n')
    assert np.isfinite(logs).all()
    tmp=dest/'complete.part.npz'
    np.savez_compressed(tmp,samples=samples,log=logs,updates=UPDATES,keep=KEEP)
    tmp.replace(dest/'complete.npz')
    print('complete',seed,flush=True)


if __name__=='__main__':
    train(int(sys.argv[1]),'--smoke' in sys.argv)
