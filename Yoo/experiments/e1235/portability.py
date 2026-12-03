"""Rebuild the actor in double precision and drive its own closed-loop plant."""
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.special import expit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1207'))
from replay import allowed_days, native, old

OUT=Path(os.environ.get('E1235_OUT',old.root/'e1235'))


def array(tensor):
    return tensor.detach().cpu().numpy().astype(np.float64)


def linear(layer):
    weight=array(layer.weight).T.copy()
    bias=0 if layer.bias is None else array(layer.bias)
    return lambda x:x@weight+bias


def actor(net):
    assert [type(layer).__name__ for layer in net]==['Linear','Tanh','Linear','Tanh','Linear']
    first,second,out=[linear(net[i]) for i in [0,2,4]]
    return lambda x:out(np.tanh(second(np.tanh(first(x)))))


def hidden(dense,norm):
    affine=linear(dense)
    scale,offset,eps=array(norm.weight),array(norm.bias),norm.eps
    def compute(x):
        y=affine(x)
        centered=y-y.mean(axis=1,keepdims=True)
        z=centered/np.sqrt((centered**2).mean(axis=1,keepdims=True)+eps)*scale+offset
        return z*expit(z)
    return compute


class Policy:
    def __init__(self,model):
        norm=model.obs_normalizer
        self.mu=norm.mean.copy()
        self.sd=np.sqrt(norm.m2/norm.n+1e-8)
        net=model.fixed_encoder.zs_net.layers
        assert [type(q).__name__ for q in net]==['Linear','LayerNorm','SiLU','Linear','LayerNorm','SiLU','Linear']
        self.h1,self.h2,self.zout=hidden(net[0],net[1]),hidden(net[3],net[4]),linear(net[6])
        self.prior,self.residual=actor(model.prior),actor(model.pi)

    def action(self,obs):
        x=np.clip((obs.astype(np.float64)-self.mu)/self.sd,-10,10)
        z=self.zout(self.h2(self.h1(x)))
        z=z/np.maximum(np.abs(z).mean(1,keepdims=True),1e-8)
        residual=self.residual(np.column_stack([x,z]))
        return np.clip(np.clip(self.prior(x[:,:11]),-1,1)+residual,-1,1).ravel()


def anchors(world,group,seeds,episodes):
    with np.load(old.root/'e1218'/f'{world}_{group}_full.npz') as z:
        np.testing.assert_equal(z['day'],[d for d,m in episodes])
        np.testing.assert_equal(z['member'],[m for d,m in episodes])
        np.testing.assert_equal(z['seeds'],seeds)
        ensemble=z['values']
    return np.stack([ensemble,*[native('full',s,world,episodes) for s in seeds]])


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days=allowed_days()
    episodes=list(product(days,range(5)))
    n=len(episodes)
    _,records=old.load_development(None)
    OUT.mkdir(exist_ok=True,parents=True)
    for world,folder in old.WORLDS.items():
        env=old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(folder/'surrogate.pkl'))
        for offset,group in enumerate(('even','odd')):
            seeds=list(range(offset,8,2))
            original=[old.load('full',s) for s in seeds]
            policies=[Policy(a) for a in original]
            obs=env.reset(episodes*5)
            ref=anchors(world,group,seeds,episodes)
            values=np.empty_like(ref)
            max_diff=np.empty((4,2,95))
            for t in range(95):
                states=obs.reshape(5,n,13)
                actions=[]
                for i,(policy,model) in enumerate(zip(policies,original,strict=True)):
                    batch=np.vstack([states[0],states[i+1]])
                    a=policy.action(batch)
                    expected=model.act_det(batch)[:,0].astype(float)
                    max_diff[i,:,t]=4500*np.abs(a-expected).reshape(2,n).max(1)
                    actions.append(a.reshape(2,n))
                actions=np.stack(actions)
                cmd=np.vstack([actions[:,0].mean(0),actions[:,1]])
                obs,_,_,done,info=env.step(cmd.ravel())
                values[:,:,t]=np.column_stack([info['air'],env.state[:,0],env.state[:,2:].max(1)]).reshape(5,n,3)
            assert done and np.isfinite(values).all() and np.isfinite(max_diff).all()
            tmp=OUT/f'{world}_{group}.partial.npz'
            np.savez_compressed(tmp,values=values,max_diff=max_diff,days=days,seeds=seeds)
            tmp.replace(OUT/f'{world}_{group}.npz')
            print('completed',world,group,'max same-input difference',max_diff.max(),flush=True)

if __name__=='__main__':
    run()
