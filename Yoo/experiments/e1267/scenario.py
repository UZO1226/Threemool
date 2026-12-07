"""Require agreement of the original Park feasibility tests at a common state."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import os
import sys
import subprocess
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e1265'))
from members import guard_view, MeasurementPI, check_step, dates, env_for, experiment, worlds

out=Path(os.environ.get('E1267_OUT',experiment.root/'e1267'))
arms=('joint_A','joint_M','mean_M','margin_M')


def scores(pred, margins):
    means, buffers=[],[]
    for omit in (-1,0,1,2,3,4):
        use=np.arange(5)!=omit
        mu=pred[use].mean(axis=0)
        sd=pred[use].std(axis=0)
        b=np.full(mu.shape,margins[-1][1])
        for upper,val in reversed(margins):
            b=np.where(sd<upper,val,b)
        means.append(mu)
        buffers.append(b)
    return np.array(means),np.array(buffers)


def accepted(mu,b,mode):
    if mode=='joint':
        value=(mu+b).max(0)
    elif mode=='mean':
        value=mu.max(0)+b[0]
    elif mode=='margin':
        value=mu[0]+b.max(0)
    else:
        raise ValueError(mode)
    return value<=4


class ScenarioTest:
    def __init__(self,guard,mode,size,verify=False):
        assert guard.bias is None and guard.extra is None and guard.dyn.n_members==5
        self.guard=guard
        self.original=guard._adaptive_ok
        self.mode=mode
        self.count=np.zeros((size,2),dtype=np.int16)
        self.verify=verify

    def __call__(self,obs,env,rows=None):
        guard=self.guard
        assert np.all(env.member==-1)
        n,k=len(obs),len(guard.grid)
        repeat=lambda x:np.repeat(x,k,axis=0)
        state=repeat(obs[:,:5].astype(float))
        zone=np.tile(guard.grid,n)[:,None]*repeat(env.x['frac'][:,env.t])
        x=np.column_stack((state,repeat(env.x['exo'][:,env.t]),zone/1000,repeat(env.prev_zone)/1000))
        pred=np.stack([np.clip(state[:,0]+models[0].predict(x),0.,guard.dyn.hi[0]) for models in guard.dyn.models])
        mu,b=scores(pred,guard.margins)
        ordinary=mu[0]+b[0]<=4
        ok=accepted(mu,b,self.mode)
        assert not (ok & ~ordinary).any()
        if self.verify:
            masks=[self.original(obs,guard_view(env,j),rows).ravel() for j in (-1,0,1,2,3,4)]
            np.testing.assert_array_equal(masks,mu+b<=4)
            np.testing.assert_array_equal(np.all(masks,axis=0),accepted(mu,b,'joint'))
        removed=(ordinary & ~ok).reshape(n,k).sum(1)
        index=np.arange(n) if rows is None else rows
        self.count[index,int(rows is not None)]+=removed.astype(np.int16)
        return ok.reshape(n,k)


@torch.no_grad()
def simulate(w,arm,smoke=False):
    assert w in worlds and arm in arms
    mode,target=arm.split('_')
    experiment.initialize()
    days=dates()[0][23:]
    if smoke:
        days=days[:2]
    env,obs=env_for(w,days)
    pi=MeasurementPI(env,3.2,4000.,1600.)
    guard=experiment.ctl.brake(experiment.shield_model)
    rule=ScenarioTest(guard,mode,len(obs),smoke)
    guard._adaptive_ok=rule
    trace,counts=[],[]
    for t in range(2 if smoke else env.T):
        pi.sp=3.35 if target=='M' and 24<=t<88 else 3.2
        rule.count.fill(0)
        action,_=guard(obs,pi(obs),guard_view(env,-1))
        obs,_,_,done,info=env.step(action)
        trace.append(np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1),pi.air)))
        counts.append(rule.count.copy())
    if smoke:
        print('six original masks, intersection and full comparator verified for two intervals')
        return
    tr=np.stack(trace,axis=1)
    ctr=np.stack(counts,axis=1)
    assert done and tr.shape==(450,95,4) and np.isfinite(tr).all()
    assert ctr.shape==(450,95,2) and ctr.min()>=0 and ctr.max()<=len(guard.grid)
    with (out/f'{w}_{arm}.npz').open('xb') as f:
        np.savez_compressed(f,day=days,plant=env.member,trace=tr,removed=ctr)
    print(w,arm,'complete',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        check_step()
        means=np.array([[3.5],[3.8],[3.3]])
        buffers=np.array([[0.1],[0.2],[0.5]])
        assert accepted(means,buffers,'joint')[0] and (means.max()+buffers.max()>4)
        assert not accepted(means+0.001,buffers,'joint')[0]
        simulate('v11','joint_M',True)
    elif len(sys.argv)==3:
        simulate(*sys.argv[1:])
    else:
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(max_workers=8) as pool:
            tasks=[pool.submit(subprocess.run,[sys.executable,__file__,w,a],check=True) for w,a in product(worlds,arms)]
            for task in tasks:
                task.result()
