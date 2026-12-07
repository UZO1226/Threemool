"""Deploy a locked rule repeatedly on its own simulated day with disjoint decisions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
import subprocess
import numpy as np
import pandas as pd
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1275'))
from reachable import base,gate,root
out=Path(os.environ.get('E1279_OUT',root/'e1279'))
policies=('v11','past148','always_S')


def first_paths(world,tr):
    with np.load(root/'e1275'/f'{world}_reachable.npz') as z:
        reference=z['trace'][225:225+len(tr)]
    with np.load(root/'e1277'/f'{world}.npz') as z:
        ix={tuple(k):j for j,k in enumerate(z['keys'])}
        branches=z['paths']
    n=0
    for row,path in enumerate(tr):
        times=np.flatnonzero(path[:,7]>=0)
        end=times[0] if len(times) else 95
        np.testing.assert_array_equal(path[:end,:7],reference[row,:end])
        if len(times):
            j=ix[row+225,end]
            arm=int(path[end,7])
            np.testing.assert_array_equal(path[end:end+12,:7],branches[arm,j,:,:7])
            assert (np.diff(times)>=12).all()
            n+=1
    return n


@torch.no_grad()
def feedback(env,obs,policy,limits,rule):
    pi=base.MeasurementPI(env,3.2,4000.,1600.)
    shield=base.experiment.ctl.brake(base.experiment.shield_model)
    last=before=None
    past=obs[:,0].astype(float)
    past_full=env.state[:,0].copy()
    next_free=np.zeros(len(obs),int)
    suppress_until=np.zeros(len(obs),int)
    rows=[]
    for t in range(env.T):
        now=obs[:,0].astype(float)
        raw_nh=env.state[:,0].copy()
        chosen=np.full(len(obs),-1,int)
        restore=np.zeros(len(obs),bool)
        if policy!='A' and 24<=t<88:
            restore=gate(now,past,last,limits,'reachable')
            available=(t<=83)&(t>=next_free)&(now<4)&restore
            if policy=='always_S':
                chosen[available]=1
            else:
                feature=last if rule.feature=='air' else raw_nh-past_full
                chosen[available]=(feature[available]<=rule.threshold).astype(int)
            next_free[available]=t+12
            suppress_until[chosen==1]=t+4
            restore &= t>=suppress_until
            pi.sp=np.where(restore,3.2,3.35)
        else:
            pi.sp=3.2
        action=pi(obs)
        request,_=shield(obs,action,base.guard_view(env,-1))
        command=(np.clip(request.astype(float),-1,1)+1)*4500
        applied=base.apply_limits(command,limits,last,before)
        proposal=pi.air.copy()
        pi.air=base.corrected(proposal,applied,command)
        before,last,past,past_full=last,applied,now,raw_nh
        obs=base.advance(env,applied)
        rows.append(np.column_stack((applied,env.state[:,0],env.state[:,2:].max(1),command,
                                     proposal,pi.air,restore,chosen)))
    tr=np.stack(rows,axis=1)
    assert np.isfinite(tr).all()
    return tr


@torch.no_grad()
def run(world,policy,smoke=False):
    base.experiment.initialize()
    with np.load(root/'e1275'/f'{world}_reachable.npz') as z:
        days=z['day'][45:46 if smoke else 90]
        limits=z['limits']
    rules=pd.read_csv(here.parent/'e1278/rules.csv',float_precision='round_trip')
    rule=None
    if policy!='always_S':
        rule=rules[(rules.source==policy)&(rules.policy=='combined')].iloc[0]
        assert (rule.left,rule.right)==(1,0) and rule.feature in ('air','delta_NH4')
    env,obs=base.env_for(world,days)
    tr=feedback(env,obs,policy,limits,rule)
    n=first_paths(world,tr)
    if not smoke:
        with (out/f'{world}_{policy}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,trace=tr)
    print(world,policy,len(days),'dates;',n,'first branch checks;',sum((tr[:,:,7]>=0).ravel()),'decisions',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        run('v11','past148',True)
    elif len(sys.argv)==3:
        run(*sys.argv[1:])
    else:
        out.mkdir(exist_ok=False)
        with ThreadPoolExecutor(6) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w,p],check=True)
                  for w in ('v11','past148') for p in policies]
            for job in jobs:
                job.result()
