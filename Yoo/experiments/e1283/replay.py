"""Stress-test locked feedback policies with paired factual transition residuals."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1279'))
from rollout import base, feedback, root

out=Path(os.environ.get('E1283_OUT',root/'e1283'))
strengths=(0.,.5,1.)


def factual(env):
    x=env.x
    zones=x['air'][:,:,None]*x['frac']
    np.testing.assert_allclose(zones,x['zone'],atol=1e-9,rtol=0)
    predictions=[]
    prev=env.prev_zone
    for t in range(env.T):
        flow=zones[:,t]
        predictions.append(env.dyn.step(x['state'][:,t],x['exo'][:,t],flow,prev,env.member))
        prev=flow
    return np.stack(predictions,axis=1)


class CorrectedDynamics:
    """Only the simulated plant receives the member-specific residual after each transition."""
    def __init__(self,env,predicted,alpha):
        self.engine=env.dyn
        self.env=env
        self.predicted=predicted
        self.alpha=alpha
        self.clipped=np.zeros(5,dtype=int)
        self.trace=[]

    def step(self,state,exo,zone,previous,member):
        t=self.env.t
        p=self.engine.step(state,exo,zone,previous,member)
        measured=self.env.x['state'][:,t+1]
        ref=self.predicted[:,t]
        # At full correction, this ordering exactly recovers measured when p equals ref.
        if self.alpha==1:
            corrected=measured+(p-ref)
        else:
            corrected=p+self.alpha*(measured-ref)
        self.clipped+=(corrected<0).sum(0)
        corrected=np.maximum(corrected,0)
        self.trace.append(corrected.copy())
        return corrected


def main(world,smoke):
    base.experiment.initialize()
    policy={'v11':'past148','past148':'v11'}[world]
    with np.load(root/'e1260/locked.npz') as z:
        days,blocks=z['days'][68:],z['blocks'][68:]
    if smoke:
        days,blocks=days[:1],blocks[:1]
    with np.load(root/'e1275'/f'{world}_reachable.npz') as z:
        np.testing.assert_array_equal(z['day'][45:45+len(days)],days)
        limits=z['limits']
    rules=pd.read_csv(here.parent/'e1278/rules.csv',float_precision='round_trip')
    rule=rules[(rules.source==policy)&(rules.policy=='combined')].iloc[0]
    env,_=base.env_for(world,days)
    prediction=factual(env)
    wrapper=CorrectedDynamics(env,prediction,1)
    env.dyn=wrapper
    for t in range(env.T):
        base.advance(env,env.x['air'][:,t])
        np.testing.assert_allclose(env.state,env.x['state'][:,t+1],atol=1e-9,rtol=0)
    flows,states,floors=[],[],[]
    for alpha in strengths:
        for arm in ('A',policy):
            env,obs=base.env_for(world,days)
            plant=CorrectedDynamics(env,prediction,alpha)
            env.dyn=plant
            trace=feedback(env,obs,arm,limits,rule)
            if alpha==0:
                baseline=arm=='A'
                f=(root/'e1274'/f'{world}_full5_track.npz' if baseline else
                   root/'e1279'/f'{world}_{policy}.npz')
                start=225 if baseline else 0
                with np.load(f) as z:
                    old=z['trace'][start:start+len(trace)]
                np.testing.assert_array_equal(trace[:,:,:old.shape[-1]],old)
            flows.append(trace[:,:,0])
            states.append(np.stack(plant.trace,axis=1))
            floors.append(plant.clipped)
    if not smoke:
        with (out/f'{world}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,scales=strengths,policy=policy,
                                flow=np.asarray(flows).reshape(3,2,len(days),5,95),
                                states=np.asarray(states).reshape(3,2,len(days),5,95,5),
                                floors=np.asarray(floors).reshape(3,2,5),
                                residual=env.x['state'][:,1:]-prediction)
    print(world,len(days),'factual states reproduced; zero-strength controls matched; all six runs completed',flush=True)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:]==['smoke'])
