"""Allocate a fixed airflow cut using only the current simulated DO ranks."""
from pathlib import Path
import os
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e1287'))
from replay import root,models,Dynamics,sklearn

out=Path(os.getenv('E1288_OUT',root/'e1288'))
arms=('uniform','high','reverse')
cut=.018

def allocate(zone,state,arm):
    air=(1-cut)*zone
    if arm=='uniform':
        return air
    idx=np.arange(len(zone))
    high=2+state[:,2:].argmax(axis=1)
    low=2+state[:,2:].argmin(axis=1)
    shift=cut*np.minimum(zone[idx,high],zone[idx,low])
    shift[high==low]=0
    if arm=='reverse':
        shift=-shift
    air[idx,high]-=shift
    air[idx,low]+=shift
    return air

def run(name,smoke):
    assert sklearn.__version__=='1.7.2'
    take=slice(0,1) if smoke else slice(None)
    with np.load(root/'e1287/inputs.npz') as z:
        days,blocks=z['days'][take],z['blocks'][take]
        state,zone,exo=[np.repeat(z[key][take],5,axis=0) for key in ('state','zone','exo')]
    with np.load(root/'e1287'/f'{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take],days)
        factual=z['factual'][take].reshape(-1,95,5)
        np.testing.assert_array_equal(state[::5,1:96],z['observed'][take])
    dyn=Dynamics(models[name])
    member=np.tile(np.arange(5),len(days))
    paths=[]
    flows=[]
    for arm in arms:
        current=state[:,0].copy()
        previous=zone[:,0]
        path=[]
        applied=[]
        for t in range(95):
            now=zone[:,t]
            air=allocate(now,current,arm)
            np.testing.assert_allclose(air.sum(1),.982*now.sum(1),rtol=0,atol=1e-9)
            assert (air>=.964*now-1e-9).all() and (air<=now+1e-9).all()
            if smoke:
                np.testing.assert_allclose(allocate(now,current,'high')+allocate(now,current,'reverse'),2*.982*now)
            raw=dyn.step(current,exo[:,t],air,previous,member)
            current=np.maximum(0,state[:,t+1]+(raw-factual[:,t]))
            previous=air
            path.append(current)
            applied.append(air)
        paths.append(np.stack(path,axis=1).reshape(len(days),5,95,5))
        flows.append(np.stack(applied,axis=1).reshape(len(days),5,95,5))
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,arms=arms,states=paths,flows=flows)
    print(name,len(days),'dates, three arms, instantaneous volume and bounds checked',flush=True)

if __name__=='__main__': run(sys.argv[1],sys.argv[2:]==['smoke'])
