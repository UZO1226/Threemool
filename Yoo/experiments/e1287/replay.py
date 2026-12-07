"""Evaluate the archived matched pair under a fixed reduction of logged flows."""
from pathlib import Path
import os
import sys
import hashlib
import numpy as np
import sklearn
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e30'))
from darrow_env import Dynamics

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1287_OUT',root/'e1287'))
models={'legacy':root/'e30/prepared/surrogate.pkl','mapped':root/'e35/zone_fix/corrected_surrogate.pkl'}
controls=('all','air2','air4')

def run(which,smoke=False):
    assert sklearn.__version__=='1.7.2'
    with np.load(out/'inputs.npz') as z:
        take=slice(0,1) if smoke else slice(None)
        days,blocks,ratio=[z[k][take] for k in ('days','blocks','ratio')]
        state,exo,zone=[np.repeat(z[k][take],5,axis=0) for k in ('state','exo','zone')]
    model=Dynamics(models[which])
    members=np.tile(np.arange(5),len(days))
    for row in model.models:
        for j in range(3):
            col=14+j+(2 if which=='mapped' else 0)
            c=np.zeros(24,int)
            c[[col,col+5]]=1
            np.testing.assert_array_equal(row[2+j].monotonic_cst,c)
    actual=state[:,1:96]
    def predict(inputs,flows,last):
        n,t=inputs.shape[:2]
        batch=[a.reshape(n*t,-1) for a in (inputs,exo[:,:t],flows,last)]
        return model.step(*batch,np.repeat(members,t)).reshape(n,t,5)
    air=zone[:,:95]
    previous=np.concatenate((air[:,:1],air[:,:-1]),axis=1)
    factual=predict(state[:,:95],air,previous)
    current=[]
    for control in controls:
        changed=air.copy()
        cols={'all':slice(None),'air2':slice(1,2),'air4':slice(3,4)}[control]
        changed[:,:,cols]*=ratio.reshape(-1,1,1)
        past=np.concatenate((air[:,:1],changed[:,:-1]),axis=1)
        direct=predict(state[:,:95],changed,past)
        current.append(np.maximum(0,actual+(direct-factual)))
        if control=='all':
            dynstate=state[:,0]
            path=[]
            for t in range(95):
                raw=model.step(dynstate,exo[:,t],changed[:,t],past[:,t],members)
                dynstate=np.maximum(0,actual[:,t]+(raw-factual[:,t]))
                path.append(dynstate)
            full=np.stack(path,axis=1)
            np.testing.assert_array_equal(full[:,0],current[0][:,0])
    observed=actual.reshape(len(days),5,95,5)[:,0]
    direct=np.stack(current).reshape(3,len(days),5,95,5)
    full=full.reshape(len(days),5,95,5)
    target=1 if which=='legacy' else 2
    assert np.max(direct[target,...,3]-observed[:,None,:,3])<=1e-9
    # Rebuild selected original and changed feature rows using individual estimators.
    for day,t,m in ((0,0,0),(len(days)//2,33,2),(len(days)-1,88,4)):
        i=day*5+m
        def scalar(s,a,b):
            x=np.r_[s,exo[i,t],a/1000.,b/1000.][None]
            return np.clip(s+np.array([fit.predict(x)[0] for fit in model.models[m]]),0,model.hi)
        now,last=air[i,t],previous[i,t]
        ref=scalar(state[i,t],now,last)
        np.testing.assert_allclose(ref,factual[i,t],atol=1e-10,rtol=0)
        scale=ratio[day,m]
        prior=full[day,m,t-1] if t else state[i,t]
        result=scalar(prior,now*scale,last*(scale if t else 1.))
        np.testing.assert_allclose(full[day,m,t],np.maximum(0,observed[day,t]+(result-ref)),atol=1e-10,rtol=0)
    if not smoke:
        with (out/f'{which}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,direct=direct,full=full,observed=observed,
                                factual=factual.reshape(len(days),5,95,5))
    print(which,len(days),'dates, mapped columns, isolated zone check and scalar transitions verified',
          hashlib.sha256(models[which].read_bytes()).hexdigest(),flush=True)

if __name__=='__main__': run(sys.argv[1],sys.argv[2:]==['smoke'])
