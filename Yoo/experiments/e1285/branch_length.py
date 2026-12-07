"""Vary state recursion while preserving intervention and prior action."""
from pathlib import Path
import os
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'e1284'))
from local_trim import base, root

out = Path(os.getenv('E1285_OUT', root/'e1285'))
lengths = (1,4,12,95)

def run(world, smoke=False):
    with np.load(root/'e1284'/f'{world}.npz') as prior:
        take = slice(0,1) if smoke else slice(None)
        days, blocks = prior['days'][take], prior['blocks'][take]
        flows = prior['flow'][2,:,take]
        uniform_reference = prior['states'][2,2,take]
    with np.load(root/'e1260/locked.npz') as lock:
        np.testing.assert_array_equal(days,lock['days'][68:][take])
    _, records = base.experiment.load_development(None)
    base.experiment.records = {d:records[d] for d in days}
    env,_ = base.env_for(world,days)
    x = env.x
    zone, actual = x['zone'], x['state']
    ratio = (flows[1].sum(-1)/flows[0].sum(-1)).reshape(-1,1)
    applied = zone*ratio[:,None]
    np.testing.assert_allclose(applied[:,:95].sum(-1),flows[2].reshape(-1,95),rtol=0,atol=1e-9)
    predictions = []
    for length in lengths:
        path = []
        for t in range(95):
            prev = zone[:,0] if t==0 else applied[:,t-1]
            current = actual[:,t] if t%length==0 else path[-1]
            factual = env.dyn.step(actual[:,t],x['exo'][:,t],zone[:,t],zone[:,max(0,t-1)],env.member)
            raw = env.dyn.step(current,x['exo'][:,t],applied[:,t],prev,env.member)
            state = np.maximum(0,actual[:,t+1]+(raw-factual))
            path.append(state)
        predictions.append(np.stack(path,axis=1).reshape(len(days),5,95,5))
    np.testing.assert_allclose(predictions[-1],uniform_reference,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(actual[::5,1:96], np.stack([records[d]['state'][1:96] for d in days]))
    # An independent scalar engine checks both the changed and factual calls.
    slow = base.experiment.fast.Dynamics(base.experiment.WORLDS[world])
    for d in sorted({0,len(days)//2,len(days)-1}):
        rec = records[days[d]]
        for t,m in ((0,0),(15,2),(74,4)):
            i = d*5+m
            last = rec['zone'][max(0,t-1)]
            def point(flow, previous):
                return slow.step(rec['state'][t:t+1],rec['exo'][t:t+1],flow[None],previous[None],np.array([m]))[0]
            factual = point(rec['zone'][t], last)
            changed = point(rec['zone'][t]*ratio[i], last*(ratio[i] if t else 1))
            expected = np.maximum(0,rec['state'][t+1]+(changed-factual))
            np.testing.assert_allclose(predictions[0][d,m,t],expected,rtol=0,atol=1e-9)
    if not smoke:
        with (out/f'{world}.npz').open('xb') as dest:
            np.savez_compressed(dest,days=days,blocks=blocks,paths=predictions,observed=actual[::5,1:96],
                                lengths=lengths,ratio=ratio.reshape(len(days),5))
    print(world,len(days),'dates, preserved flows, original full path and one-step scalar checks passed',flush=True)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:]==['smoke'])
