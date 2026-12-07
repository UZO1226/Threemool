"""Replay logged exogenous inputs and zone flows with four sensor-refresh schedules."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import subprocess
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1272'))
from replay import experiment,observations,dates,root
out=Path(os.environ.get('E1280_OUT',root/'e1280'))
arms=('F','N','O','B')


def batch(model,states,zones,exo):
    dyn=experiment.fast.FastDynamics(model)
    # Axes are arm, date, member, state. Members keep identity across resets.
    state=np.broadcast_to(states[None,:,None,0,:],(4,len(states),5,5)).copy()
    member=np.tile(np.arange(5),4*len(states))
    def expand(v):
        return np.tile(np.repeat(v,5,axis=0),(4,1))
    traces=[]
    for t in range(95):
        if t and t%12==0:
            measured=states[:,t,None,:]
            state[1,:,:,0]=measured[:,:,0]
            state[2,:,:,1:]=measured[:,:,1:]
            state[3]=measured
        state=dyn.step(state.reshape(-1,5),expand(exo[:,t]),expand(zones[:,t]),
                       expand(zones[:,max(0,t-1)]),member).reshape(4,len(states),5,5)
        traces.append(state.copy())
    paths=np.stack(traces,axis=3)
    assert np.isfinite(paths).all()
    for arm in paths[1:]:
        np.testing.assert_array_equal(paths[0,:,:,:12],arm[:,:,:12])
    return paths


def check_single(model,x,u,exo,paths):
    slow=experiment.fast.Dynamics(model)
    for j,cols in enumerate(([],[0],[1,2,3,4],list(range(5)))):
        state=x[0].copy()
        for t in range(95):
            if t>0 and not t%12:
                state[cols]=x[t,cols]
            state=slow.step(state[None],exo[t:t+1],u[t:t+1],
                            u[[max(0,t-1)]],np.array([0]))[0]
            np.testing.assert_allclose(state,paths[j,0,t],rtol=0,atol=1e-9)


def run(w,smoke=False):
    day=np.array(dates()[0][23:])
    with np.load(root/'e1260/locked.npz') as z:
        np.testing.assert_array_equal(day,z['days'][23:])
    if smoke:
        day=day[:1]
    _,records=experiment.load_development(None)
    zone,state,exo=observations(day,records)
    model=experiment.WORLDS[w]
    paths=batch(model,state,zone,exo)
    check_single(model,state[0],zone[0],exo[0],paths[:,0])
    if not smoke:
        with (out/f'{w}.npz').open('xb') as f:
            np.savez_compressed(f,days=day,arms=arms,paths=paths,truth=state)
    print(w,len(day),'dates, 95 transitions, first block and first-date member 0 matched for every arm',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        run('v11',True)
    elif len(sys.argv)==2:
        run(sys.argv[1])
    else:
        out.mkdir(exist_ok=False)
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w],check=True) for w in experiment.WORLDS]
            for job in jobs:
                job.result()
