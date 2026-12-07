"""Test equal physical additions in two disjoint pre-onset windows."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1265'))
from members import MeasurementPI, dates, experiment, guard_view, worlds

out=Path(os.environ.get('E1271_OUT',experiment.root/'e1271'))
arms=('baseline','max_early','max_late','add_early','add_late','move_early','move_late',
      'feedback_early','feedback_late')
feedback_arms=('baseline','feedback_early','feedback_late')


def schedules(air,events):
    row=np.arange(len(events))[:,None]
    early=events[:,None]+np.array([-3,-2])
    late=early+2
    donor=late+2
    amount=np.minimum.reduce([9000-air[row,early],9000-air[row,late],air[row,donor]])
    flows={arm:air.copy() for arm in arms}
    for name,window in [('early',early),('late',late)]:
        flows['max_'+name][row,window]=9000
        for mode in ('add','move','feedback'):
            plan=flows[mode+'_'+name]
            plan[row,window]+=amount
            if mode!='add':
                plan[row,donor]-=amount
    return flows,amount


def advance(env,air):
    zone=air[:,None]*env.x['frac'][:,env.t]
    env.state=env.dyn.step(env.state,env.x['exo'][:,env.t],zone,env.prev_zone,env.member)
    env.prev_air,env.prev_zone=air,zone
    env.t+=1
    return env.obs()


@torch.no_grad()
def run(world,smoke=False):
    experiment.initialize()
    with np.load(experiment.root/'e1268'/f'{world}.npz') as archive:
        days,ev=archive['day'],archive['event']
        baseline=archive['trace'][0]
    np.testing.assert_array_equal(dates()[0][23:],days)
    ids=np.flatnonzero(ev>=0)
    if smoke:
        ids=ids[:1]
    n=len(ids)
    ref=baseline[ids]
    plans,amount=schedules(ref[:,:,0],ev[ids])
    episodes=[(days[i//5],int(i%5)) for i in ids]
    traces=np.empty((len(arms),n,95,3))
    for group in [tuple(a for a in arms if a not in feedback_arms),feedback_arms]:
        env=experiment.fast.BatchEnv({d:experiment.records[d] for d in set(days[ids//5])},
                                     experiment.fast.FastDynamics(experiment.WORLDS[world]))
        obs=env.reset(episodes*len(group))
        feedback=group==feedback_arms
        if feedback:
            pi=MeasurementPI(env,3.2,4000.,1600.)
            guard=experiment.ctl.brake(experiment.shield_model)
        matrix=np.concatenate([plans[name] for name in group])
        ends=np.tile(ev[ids],len(group))
        for t in range(95):
            air=matrix[:,t].copy()
            if feedback:
                pi.sp=3.35 if 24<=t<88 else 3.2
                cmd,_=guard(obs,pi(obs),guard_view(env,-1))
                live=(np.clip(cmd.astype(float),-1,1)+1)/2*9000
                release=t>ends+2
                release[:n]=True
                air[release]=live[release]
            assert np.isfinite(air).all() and ((air>=0)&(air<=9000)).all()
            obs=advance(env,air)
            values=np.column_stack((air,env.state[:,0],env.state[:,2:].max(1)))
            for j,arm in enumerate(group):
                traces[arms.index(arm),:,t]=values[j*n:(j+1)*n]
    np.testing.assert_array_equal(traces[0],ref)
    for i,e in enumerate(ev[ids]):
        for j in (0,1):
            np.testing.assert_array_equal(traces[5+j,i,:e+3],traces[7+j,i,:e+3])
        for tr in traces:
            np.testing.assert_array_equal(tr[i,:e-3],ref[i,:e-3])
    for j in [5,6]:
        np.testing.assert_allclose(traces[j,:,:,0].sum(1)/4,ref[:,:,0].sum(1)/4,rtol=0,atol=1e-7)
    assert np.isfinite(traces).all()
    print(world,len(ids),'event paths, baseline and common-window traces match',flush=True)
    if not smoke:
        with (out/f'{world}.npz').open('xb') as stream:
            np.savez_compressed(stream,day=days,ids=ids,event=ev[ids],amount=amount,arms=arms,trace=traces)


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        a=np.full((2,95),3000.)
        e=np.array([15,90])
        a[0,12:18]=[2000,8000,5000,3000,2000,500]
        a[1,87:89]=9000
        plans,delta=schedules(a,e)
        np.testing.assert_array_equal(delta,[[2000,500],[0,0]])
        for unchanged in ('move_early','move_late'):
            np.testing.assert_array_equal(a.sum(1),plans[unchanged].sum(1))
        run('v11',True)
    elif len(sys.argv)==2:
        run(sys.argv[1])
    else:
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w],check=True) for w in worlds]
            for job in jobs:
                job.result()
