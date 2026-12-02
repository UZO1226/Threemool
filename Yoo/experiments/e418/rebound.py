"""Predict the paired change in subsequent air after choosing the larger flow."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e416"))
import price as prior

VOLUME = prior.pi.AIR_MAX*.25
NODES = np.arange(15)
SLOTS = np.array([(int(n)+1).bit_length()-1 for n in range(15)])


def features(obs, actions, slot):
    return np.concatenate((obs,actions[..., [0,1,4]]/prior.pi.AIR_MAX,
                           (actions[...,2]-actions[...,3])[...,None],
                           np.broadcast_to(slot,obs.shape[:-1])[...,None]/3.),axis=-1)


@dataclass
class Samples:
    x: np.ndarray
    step: np.ndarray
    target: np.ndarray


def samples(c):
    volume = c.paths[:,:,:,0].sum(axis=2)*.25
    width = 1 << SLOTS
    prefix = NODES-(width-1)
    high_minus_low = (volume[prefix+width]-volume[prefix])/VOLUME
    step = (c.actions[...,1]-c.actions[...,0])/prior.pi.AIR_MAX
    np.testing.assert_allclose(high_minus_low[~(step>0)],0.,rtol=0,atol=1e-10)
    return Samples(features(c.sensors,c.actions,SLOTS[:,None]),step,high_minus_low)


@dataclass
class Regression:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    intercept: float

    def predict(self,x,delta):
        residual=self.intercept+np.sum((x-self.center)/self.scale*self.weight,axis=-1)
        return np.where(delta>0,delta+residual,0.)


def fit(data,keep):
    xs,ys,ws=[],[],[]
    for sample in data.values():
        valid=keep[None,:] & (sample.step>0)
        xs.append(sample.x[valid])
        ys.append((sample.target-sample.step)[valid])
        ws.append(np.broadcast_to(2.**-SLOTS[:,None],valid.shape)[valid])
    x,y,w=np.concatenate(xs),np.concatenate(ys),np.concatenate(ws)
    if len(x)==0:
        return Regression(np.zeros(x.shape[-1]),np.ones(x.shape[-1]),np.zeros(x.shape[-1]),0.)
    w=w/w.sum()
    center=np.sum(x*w[:,None],axis=0)
    scale=np.sqrt(np.sum((x-center)**2*w[:,None],axis=0))
    scale=np.where(scale>1e-8,scale,1.)
    x=(x-center)/scale
    intercept=float(w@y)
    gram=x.T@(w[:,None]*x)+.001*np.eye(x.shape[1])
    weight=np.linalg.solve(gram,x.T@(w*(y-intercept)))
    return Regression(center,scale,weight,intercept)


def choose(actions,cost,price):
    low,high,lr,hr,base=np.moveaxis(actions,-1,0)
    gain=lr-hr
    ratio=np.divide(gain,cost,out=np.zeros_like(gain),where=cost!=0)
    larger=np.where(cost>0,price<ratio,np.where(cost<0,price>ratio,gain>0))
    larger=np.where(np.isposinf(price),(cost<0)|((cost==0)&(gain>0)),larger)
    larger=np.where(price==0,(gain>0)|((gain==0)&(base==high)),larger)
    # Negative price is reserved for the separately available fixed-low policy.
    return (price>=0)&(high>low)&larger


def route(actions,volume,prices):
    rows=np.arange(actions.shape[1])
    prefix=np.zeros(np.broadcast_shapes(prices.shape,(len(rows),)),int)
    for slot in range(4):
        width=1<<slot
        node=width-1+prefix
        prefix+=width*choose(actions[node,rows],volume[node,rows],prices)
    return prefix


def grid(cases,volumes,keep):
    cutoffs=[np.array([0.,np.nextafter(0.,1.),np.inf])]
    for w,c in cases.items():
        v=volumes[w][:,keep]
        a=c.actions[:,keep]
        use=(a[...,1]>a[...,0])&(v!=0)
        ratio=(a[...,2]-a[...,3])[use]/v[use]
        pos=ratio[(ratio>0)&np.isfinite(ratio)]
        cutoffs.extend([pos,np.nextafter(pos,np.inf)])
    return np.r_[-1.,np.unique(np.concatenate(cutoffs))[::-1]]


def select(cases,volumes,keep,options):
    pieces=[]
    for w,c in cases.items():
        pieces.append((c.actions[:,keep],volumes[w][:,keep],
                       prior.capacity.contributions(c.paths[:,keep],c.neutral[keep])))
    rows=np.arange(keep.sum())
    best,selected=-np.inf,-1.
    for i in range(0,len(options),128):
        prices=options[i:i+128]
        totals=[cost[rows,route(actions,volume,prices[:,None])].sum(axis=1) for actions,volume,cost in pieces]
        all_cost=np.concatenate(totals,axis=1)
        safe=(all_cost[...,1:]<=prior.capacity.LIMIT[1:]+1e-10).all(axis=(1,2))
        scores=np.where(safe,-all_cost[...,0].max(axis=1),-np.inf)
        for p,score in zip(prices,scores):
            if score>best+1e-10:
                selected,best=float(p),float(score)
    if np.isfinite(best):
        minima=[]
        for w,c in cases.items():
            indices=np.flatnonzero(keep)
            mask=route(c.actions[:,keep],volumes[w][:,keep],np.full(len(indices),selected))
            for end in prior.capacity.ENDS:
                ref=prior.capacity.report.physical(c.neutral[keep],end).mean(0)
                d=prior.capacity.report.physical(c.paths[mask,indices],end).mean(0)-ref
                assert (d[1:]<=prior.capacity.LIMIT[1:]+1e-8).all()
                minima.append(-100*d[0]/ref[0])
        np.testing.assert_allclose(min(minima),best,atol=1e-8,rtol=0)
    return selected,best


def test():
    actions=np.array([[0,1,1,0,0],[0,1,0,1,0],[0,1,0,0,1],[1,1,0,0,1]],float)
    v=np.array([.5,-.5,0.,0.])
    np.testing.assert_array_equal(choose(actions,v,np.nextafter(2.,0)),[1,0,0,0])
    np.testing.assert_array_equal(choose(actions,v,2.),[0,0,0,0])
    np.testing.assert_array_equal(choose(actions,v,np.nextafter(2.,np.inf)),[0,1,0,0])
    np.testing.assert_array_equal(choose(actions,v,0.),[1,0,1,0])
    np.testing.assert_array_equal(choose(actions,v,np.inf),[0,1,0,0])
