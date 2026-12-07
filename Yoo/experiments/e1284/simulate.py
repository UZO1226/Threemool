"""Small proportional changes to logged commands with matched-volume timing controls."""
import os
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1283'))
from replay import base, factual, CorrectedDynamics, root

out=Path(os.environ.get('E1284_OUT',root/'e1284'))
scales=(0.,.5,1.)
arms=('logged','guard','uniform')


def rollout(world,days,prediction,alpha,arm,ratio=None):
    env,_=base.env_for(world,days)
    plant=CorrectedDynamics(env,prediction,alpha)
    env.dyn=plant
    previous=env.state[:,0].copy()
    applied=[]
    for t in range(env.T):
        current=env.state[:,0].copy()
        flow=env.x['air'][:,t]
        if arm=='guard' and t:
            eligible=current+4*np.maximum(0,current-previous)<4
            flow=flow*np.where(eligible,.98,1.)
        if arm=='uniform':
            flow=flow*ratio
        base.advance(env,flow)
        applied.append(flow)
        previous=current
    states=np.stack(plant.trace,axis=1)
    return np.stack(applied,axis=1),states


def main(world,smoke=False):
    # No controller or learned shield is needed for a proportional change to the log.
    _,records=base.experiment.load_development(None)
    with np.load(root/'e1260/locked.npz') as z:
        days,blocks=z['days'][68:],z['blocks'][68:]
    if smoke:
        days,blocks=days[:1],blocks[:1]
    base.experiment.records={d:records[d] for d in days}
    env,_=base.env_for(world,days)
    prediction=factual(env)
    recorded=env.x['air'][:,:95]
    measured=env.x['state'][:,1:96]
    saved_flow,saved_states=[],[]
    for alpha in scales:
        ref,reference_state=rollout(world,days,prediction,alpha,'logged')
        guard,guard_state=rollout(world,days,prediction,alpha,'guard')
        ratio=guard.sum(1)/ref.sum(1)
        uniform,uniform_state=rollout(world,days,prediction,alpha,'uniform',ratio)
        np.testing.assert_array_equal(ref,recorded)
        np.testing.assert_allclose(guard.sum(1),uniform.sum(1),atol=1e-8,rtol=0)
        assert np.all(guard>=.98*ref) and np.all(guard<=ref)
        if alpha==1:
            np.testing.assert_allclose(reference_state,measured,atol=1e-9,rtol=0)
        if alpha==0:
            with np.load(root/'e1280'/f'{world}.npz') as old:
                idx=[list(old['days']).index(d) for d in days]
                np.testing.assert_allclose(reference_state,old['paths'][0,idx].reshape(-1,95,5),atol=1e-9,rtol=0)
        saved_flow.append([ref,guard,uniform])
        saved_states.append([reference_state,guard_state,uniform_state])
    if not smoke:
        with (out/f'{world}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,scales=scales,arms=arms,
                    states=np.asarray(saved_states).reshape(3,3,len(days),5,95,5),
                    flow=np.asarray(saved_flow).reshape(3,3,len(days),5,95),initial=env.x['state'][::5,0])
    print(world,len(days),'dates; historical trajectories at zero and full correction and matched volumes verified',flush=True)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:]==['smoke'])
