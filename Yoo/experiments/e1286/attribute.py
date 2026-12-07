"""Substitute three groups of state inputs on the frozen uniform-trim trajectory."""
from itertools import permutations
from pathlib import Path
import os
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e1285'))
from branch_length import base,root

out=Path(os.getenv('E1286_OUT', root/'e1286'))
group_bits=np.array([1,2,4,4,4])

def contributions(outputs):
    values=np.zeros((3,)+outputs.shape[1:])
    for order in permutations(range(3)):
        mask=0
        for group in order:
            updated=mask | (1<<group)
            values[group]+=outputs[updated]-outputs[mask]
            mask=updated
    return values/6

def run(world,smoke):
    take=slice(0,1) if smoke else slice(None)
    with np.load(root/'e1285'/f'{world}.npz') as z:
        days,blocks=z['days'][take],z['blocks'][take]
        paths=z['paths'][:,take]
        ratios=z['ratio'][take].reshape(-1,1)
        measured=z['observed'][take]
    with np.load(root/'e1260/locked.npz') as z:
        np.testing.assert_array_equal(days,z['days'][68:][take])
    _,records=base.experiment.load_development(None)
    base.experiment.records={day:records[day] for day in days}
    env,_=base.env_for(world,days)
    state,zone,exo=[env.x[key] for key in ('state','zone','exo')]
    full=paths[-1].reshape(-1,95,5)
    trimmed=zone*ratios[:,None]
    slow=base.experiment.fast.Dynamics(base.experiment.WORLDS[world])
    outputs=np.empty((8,len(days)*5,95))
    for t in range(95):
        logged=state[:,t]
        simulated=full[:,t-1] if t else logged
        prev=trimmed[:,t-1] if t else zone[:,0]
        factual=env.dyn.step(logged,exo[:,t],zone[:,t],zone[:,max(0,t-1)],env.member)[:,0]
        for mask in range(8):
            mixed=np.where((group_bits & mask)!=0,simulated,logged)
            pred=env.dyn.step(mixed,exo[:,t],trimmed[:,t],prev,env.member)[:,0]
            outputs[mask,:,t]=np.maximum(0,state[:,t+1,0]+(pred-factual))
            if t in (0,37,87):
                d=min(len(days)-1,{0:0,37:22,87:44}[t])
                m=t%5
                rec=records[days[d]]
                j=d*5+m
                def point(st,a,b):
                    return slow.step(st[None],rec['exo'][t:t+1],a[None],b[None],np.array([m]))[0,0]
                previous_zone=rec['zone'][max(0,t-1)]
                src=paths[-1,d,m,t-1] if t else rec['state'][0]
                hybrid=rec['state'][t].copy()
                for group,cols in enumerate(([0],[1],[2,3,4])):
                    if mask & (1<<group): hybrid[cols]=src[cols]
                direct=point(rec['state'][t],rec['zone'][t],previous_zone)
                change=point(hybrid,rec['zone'][t]*ratios[j],previous_zone*(ratios[j] if t else 1))
                np.testing.assert_allclose(outputs[mask,j,t],max(0,rec['state'][t+1,0]+(change-direct)),rtol=0,atol=1e-9)
    outputs=outputs.reshape(8,len(days),5,95)
    np.testing.assert_array_equal(outputs[0],paths[0,...,0])
    np.testing.assert_array_equal(outputs[-1],paths[-1,...,0])
    phi=contributions(outputs)
    np.testing.assert_allclose(outputs[0]+phi.sum(0),outputs[-1],atol=1e-12,rtol=0)
    if not smoke:
        with (out/f'{world}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,outputs=outputs,phi=phi,observed=measured[...,0])
    print(world,len(days),'dates, both endpoint paths, all sums and 24 scalar predictions checked')

if __name__=='__main__': run(sys.argv[1],sys.argv[2:]==['smoke'])
