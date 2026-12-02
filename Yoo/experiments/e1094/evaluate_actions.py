"""Matched closed-loop action selection using existing final policy checkpoints."""
import argparse
from pathlib import Path
import sys
import joblib
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1093'))
from evaluate_five import world, noise_for, CONDITIONS
from five_inputs import DROP, evaluation, T, ROOT

OUT=ROOT/'e1094'
POLICIES=('five_frozen','thirteen_frozen','thirteen_full')
MODES=('original','force2','replace0','rank')
SPECS=[(p,m) for p in POLICIES for m in MODES]


class Filter:
    def __init__(self,agent,policy,mode,env,rows):
        self.agent=agent
        self.obs_normalizer=agent.obs_normalizer
        self._t=agent._t
        self.policy=policy
        self.mode=mode
        self.env=env
        self.rows=rows
        self.records=[]

    def dist(self,x):
        if self.policy=='five_frozen':
            x=x.clone()
            x[:,DROP]=0
        dist=self.agent.dist(x)
        logits=dist.logits[:,0,:]
        proposed=dist.probs[:,0,:].argmax(-1)
        allowed=1+logits[:,1:].argmax(-1)
        nh=self.env.state[self.rows,0].copy()
        eligible=torch.from_numpy((self.env.t>0)&(nh>.3))
        chosen=proposed.clone()
        if self.mode=='force2':
            chosen[eligible]=2
        elif self.mode=='replace0':
            chosen[eligible & (proposed==0)]=2
        elif self.mode=='rank':
            replace=eligible & (proposed==0)
            chosen[replace]=allowed[replace]
        self.records.append(np.stack([proposed.numpy(),allowed.numpy(),chosen.numpy(),
                                      eligible.numpy()],axis=-1).astype(np.uint8))
        return torch.distributions.Categorical(probs=torch.nn.functional.one_hot(chosen,4).float().unsqueeze(1))


def run(seed,cond,smoke=False):
    target=OUT/f'seed{seed}/{cond}.npz'
    if target.exists() and not smoke:return
    env,floor,eps,n=world(cond)
    model=joblib.load(ROOT/'e225/feedback.joblib')
    days,members=map(np.array,zip(*eps))
    agents={}
    original={}
    for p in POLICIES:
        arm='full' if p=='thirteen_full' else 'frozen'
        five=p=='five_frozen'
        agent=T.new(arm,seed)
        src=(ROOT/'e1093' if five else T.OUT)/f'seed{seed}'
        agent.load(src/'240' if five else src/arm/'240')
        agents[p]=agent
        with np.load(src/f'{cond}.npz') as z:
            np.testing.assert_array_equal(z['day'],days)
            np.testing.assert_array_equal(z['member'],members)
            np.testing.assert_array_equal(z['draws'],evaluation.DRAWS)
            ix=list(z['updates']).index(240) if five else np.flatnonzero(
                (z['mode']=='greedy')&(z['update']==240)&(z['arm']==arm)).item()
            original[p]=z['metrics'][:,ix]
    metrics,records=[],[]
    draws=evaluation.DRAWS[:1] if smoke else evaluation.DRAWS
    for j,draw in enumerate(draws):
        filters=[Filter(agents[p],p,m,env,slice(i*len(eps),(i+1)*len(eps)))
                 for i,(p,m) in enumerate(SPECS)]
        _,hs=T.rollout(filters,env,model,floor,eps,None,[False]*len(filters),
                       noise=noise_for(draw,n,eps))
        vals=np.stack([T.base.metrics(h) for h in hs])
        rec=np.stack([f.records for f in filters])
        assert rec.shape==(12,7,len(eps),4) and np.isfinite(vals).all()
        assert not rec[:,0,:,3].any()
        for i,(p,m) in enumerate(SPECS):
            prop,alternate,act,elig=np.moveaxis(rec[i],-1,0)
            expected=prop.copy()
            if m=='original':
                np.testing.assert_allclose(vals[i],original[p][j],atol=1e-7,rtol=0)
            if m=='force2':expected[elig==1]=2
            if m in ('rank','replace0'):
                use=(elig==1)&(prop==0)
                expected[use]=alternate[use] if m=='rank' else 2
            np.testing.assert_array_equal(expected,act)
        metrics.append(vals);records.append(rec)
    if not smoke:
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix('.part.npz')
        np.savez_compressed(tmp,metrics=metrics,decisions=records,day=days,member=members,
                            policy=[p for p,_ in SPECS],mode=[m for _,m in SPECS],draws=draws)
        tmp.replace(target)
    print(seed,cond,'smoke' if smoke else 'complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('condition',choices=CONDITIONS)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    run(a.seed,a.condition,a.smoke)
