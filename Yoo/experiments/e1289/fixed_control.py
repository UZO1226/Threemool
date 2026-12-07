"""Simulate fixed and sensor-selected zone pairs at matched instantaneous exposure."""
from pathlib import Path
import os
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e1288'))
from allocation import root,models,Dynamics,sklearn

out=Path(os.getenv('E1289_OUT',root/'e1289'))
rates=(.0022,.01)
arms=('fixed','rank')

def action(zone,state,rate,arm):
    air=.982*zone
    move=np.minimum(rate*air.sum(1),.08*zone[:,2:].min(1))
    i=np.arange(len(air))
    source=np.full(len(air),4)
    dest=np.full(len(air),3)
    if arm=='rank':
        values=state[:,2:]
        varying=values.max(1)>values.min(1)
        source[varying]=2+values[varying].argmax(1)
        dest[varying]=2+values[varying].argmin(1)
    air[i,source]-=move
    air[i,dest]+=move
    return air

def run(model,smoke):
    assert sklearn.__version__=='1.7.2'
    take=slice(0,1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks=z['days'][take],z['blocks'][take]
        state,zone,exo=[np.repeat(z[k][take],5,axis=0) for k in ('state','zone','exo')]
    with np.load(root/'e1287'/f'{model}.npz') as z:
        np.testing.assert_array_equal(days,z['days'][take])
        factual=z['factual'][take].reshape(-1,95,5)
    dyn=Dynamics(models[model])
    members=np.tile(np.arange(5),len(days))
    shape=(2,2,len(days),5,95,5)
    flows,states=np.empty(shape),np.empty(shape)
    for k,rate in enumerate(rates):
        for j,arm in enumerate(arms):
            prev=zone[:,0]
            current=state[:,0]
            for t in range(95):
                logged=zone[:,t]
                air=action(logged,current,rate,arm)
                np.testing.assert_allclose(air.sum(1),.982*logged.sum(1),atol=1e-9,rtol=0)
                assert (air>=.902*logged-1e-9).all() and (air<=1.062*logged+1e-9).all()
                pred=dyn.step(current,exo[:,t],air,prev,members)
                current=np.maximum(0,state[:,t+1]+(pred-factual[:,t]))
                prev=air
                flows[k,j,:,:,t]=air.reshape(len(days),5,5)
                states[k,j,:,:,t]=current.reshape(len(days),5,5)
        size=np.abs(flows[k]-.982*zone[:,:95].reshape(len(days),5,95,5)).sum(-1)/2
        np.testing.assert_allclose(size[0],size[1],atol=1e-10,rtol=0)
    if not smoke:
        with (out/f'{model}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=arms,rates=rates,flows=flows,states=states)
    print(model,len(days),'dates, 4 arms, matched flow, matched movement and bounds confirmed')

if __name__=='__main__': run(sys.argv[1],sys.argv[2:]==['smoke'])
