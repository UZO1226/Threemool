"""Replay fixed applied flows and branch on the factual plant state."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e1265'))
from members import dates, env_for, experiment, worlds

out=Path(os.environ.get('E1268_OUT',experiment.root/'e1268'))
arms=('reference','max1','max4','max16','advance','extra','maxday')
grid=np.arange(0.,9001.,250.)


def schedules(air,nh,initial):
    previous=np.column_stack((initial,nh[:,:-1]))
    new=(previous<=4)&(nh>4)
    eligible=new.copy()
    eligible[:,:15]=False
    eligible[:,91:]=False
    event=np.where(eligible.any(1),eligible.argmax(1),-1)
    flows={a:air.copy() for a in arms}
    flows['maxday'].fill(9000)
    for ep in np.flatnonzero(event>=0):
        t=event[ep]
        for h in (1,4,16):
            flows[f'max{h}'][ep,t-h+1:t+1]=9000
        early=slice(t-3,t+1)
        late=slice(t+1,t+5)
        delta=np.minimum(np.minimum(9000-air[ep,early],air[ep,late]),1000)
        flows['advance'][ep,early]+=delta
        flows['extra'][ep,early]+=delta
        flows['advance'][ep,late]-=delta
    return flows,event,new


def run(w,smoke=False):
    experiment.initialize()
    days=dates()[0][23:]
    if smoke:
        days=days[:2]
    env,_=env_for(w,days)
    n=len(env.state)
    with np.load(experiment.root/'e1265'/f'{w}_full5_M.npz') as z:
        np.testing.assert_array_equal(z['day'][:len(days)],days)
        ref=z['trace'][:n,:,:3]
    initial=env.state.copy()
    flows,event,new=schedules(ref[:,:,0],ref[:,:,1],initial[:,0])
    np.testing.assert_allclose(flows['advance'].sum(1),flows['reference'].sum(1),rtol=0,atol=1e-8)
    tr=np.empty((len(arms),n,95,3))
    keys,grids=[],[]
    for a,arm in enumerate(arms):
        state,prev=initial.copy(),env.x['zone'][:,0].copy()
        air=flows[arm]
        assert np.all((air>=0)&(air<=9000))
        for t in range(95):
            frac,exo=env.x['frac'][:,t],env.x['exo'][:,t]
            if arm=='reference':
                pos=np.flatnonzero(ref[:,t,1]>4)
                if len(pos):
                    cand=np.column_stack((np.broadcast_to(grid,(len(pos),len(grid))),air[pos,t]))
                    row=np.repeat(pos,cand.shape[1])
                    nxt=env.dyn.step(state[row],exo[row],cand.ravel()[:,None]*frac[row],prev[row],env.member[row])
                    levels=np.column_stack((nxt[:,0],nxt[:,2:].max(1))).reshape(len(pos),-1,2)
                    np.testing.assert_array_equal(levels[:,-1],ref[pos,t,1:])
                    keys.append(np.column_stack((pos,np.full(len(pos),t))))
                    grids.append(levels)
            zone=air[:,t,None]*frac
            state=env.dyn.step(state,exo,zone,prev,env.member)
            prev=zone
            tr[a,:,t]=np.column_stack((air[:,t],state[:,0],state[:,2:].max(1)))
        if arm=='reference':
            np.testing.assert_array_equal(tr[a],ref)
    assert np.isfinite(tr).all()
    idx=np.concatenate(keys) if keys else np.empty((0,2),int)
    trials=np.concatenate(grids) if grids else np.empty((0,len(grid)+1,2))
    if smoke:
        print(w,'two-day replay and grid factual actions match',flush=True)
        return
    with (out/f'{w}.npz').open('xb') as stream:
        np.savez_compressed(stream,day=days,plant=env.member,initial=initial[:,0],event=event,
                            trace=tr,arms=arms,grid=grid,index=idx,levels=trials)
    print(w,len(idx),int((event>=0).sum()),'complete',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        air=np.full((4,95),4500.)
        nh=np.zeros_like(air)
        nh[0,15]=nh[1,90]=nh[2,14]=nh[3,91]=5.
        air[0,15]=9000.
        f,e,_=schedules(air,nh,np.zeros(4))
        np.testing.assert_array_equal(e,[15,90,-1,-1])
        np.testing.assert_array_equal(air.sum(1),f['advance'].sum(1))
        assert f['advance'][0,12]==5500 and f['advance'][0,16]==3500 and f['advance'][0,19]==4500
        run('v11',True)
    elif len(sys.argv)==2:
        run(sys.argv[1])
    else:
        out.mkdir(exist_ok=False,parents=True)
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w],check=True) for w in worlds]
            for job in jobs:
                job.result()
