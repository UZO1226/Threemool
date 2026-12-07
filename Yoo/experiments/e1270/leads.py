"""Hold pulse duration and episode fixed while changing when the pulse starts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'e1265'))
from members import MeasurementPI, dates, experiment, guard_view, worlds

out = Path(os.environ.get('E1270_OUT',experiment.root/'e1270'))
leads = np.array([0,15,30,45,60])


def observed_crossing(previous, current, t):
    return (16 <= t <= 91) & (previous <= 4.) & (current > 4.)


@torch.no_grad()
def simulate(world, smoke=False):
    experiment.initialize()
    days = np.asarray(dates()[0][23:])
    with np.load(experiment.root/'e1268'/f'{world}.npz') as data:
        np.testing.assert_array_equal(data['day'],days)
        events = data['event']
        base = data['trace'][0]
    with np.load(experiment.root/'e1269'/f'{world}_oracle.npz') as data:
        full_hour = data['trace']
    selected = np.arange(len(events))
    if smoke:
        selected = np.array([np.flatnonzero(events<0)[0],np.flatnonzero(events>=0)[0]])
    eligible = selected[events[selected]>=0]
    # The observation-triggered controller runs on every selected path.
    # The look-ahead arms share the archived baseline on paths without an event.
    paths = np.concatenate([selected]+[eligible]*4)
    arm = np.repeat(np.arange(5),[len(selected)]+[len(eligible)]*4)
    episodes = [(days[i//5],int(i%5)) for i in paths]
    env = experiment.fast.BatchEnv({d:experiment.records[d] for d in days},experiment.fast.FastDynamics(experiment.WORLDS[world]))
    obs = env.reset(episodes)
    pi = MeasurementPI(env,3.2,4000.,1600.)
    guard = experiment.ctl.brake(experiment.shield_model)
    start = np.full(len(paths),-1,dtype=int)
    forecast = arm>0
    start[forecast] = events[paths[forecast]]+1-leads[arm[forecast]]//15
    traces = np.broadcast_to(base,(5,*base.shape)).copy()
    previous = obs[:,0].copy()
    count = np.zeros(len(paths),int)
    for t in range(95):
        current = obs[:,0].copy()
        fire = (arm==0)&(start<0)&observed_crossing(previous,current,t)
        start[fire] = t
        force = (start>=0)&(start<=t)&(t<start+4)
        pi.sp = 3.35 if 24 <= t < 88 else 3.2
        action,_ = guard(obs,pi(obs),guard_view(env,-1))
        action[force] = 1.
        obs,_,_,done,info = env.step(action)
        values = np.column_stack([info['air'],env.state[:,0],env.state[:,2:].max(1)])
        before = (start<0)|(t<start)
        np.testing.assert_array_equal(values[before],base[paths[before],t])
        np.testing.assert_array_equal(values[arm==4],full_hour[paths[arm==4],t])
        assert (values[force,0]==9000.).all()
        traces[arm,paths,t]=values
        count+=force
        previous=current
    assert done and np.isfinite(traces).all()
    np.testing.assert_array_equal(count,4*(start>=0))
    starts = np.full((5,len(events)),-1,dtype=int)
    starts[arm,paths] = start
    target = np.where(events[selected]>=0,events[selected]+1,-1)
    differences = np.count_nonzero(starts[0,selected]!=target)
    print(world,'evaluated rows',len(paths),'rounded observation mismatches',differences,flush=True)
    if not smoke:
        with (out/f'{world}.npz').open('xb') as stream:
            np.savez_compressed(stream,day=days,lead=leads,start=starts,event=events,trace=traces)
    return differences


if __name__=='__main__':
    if sys.argv[1:]==['smoke']:
        for t in [15,16,91,92]:
            assert observed_crossing(4,4.01,t)==(16<=t<=91)
            assert not observed_crossing(4.01,4.02,t)
        for e in [15,90]:
            for lead in leads:
                s=e+1-lead//15
                assert 0<=s and s+3<=94
        simulate('v11',True)
    elif len(sys.argv)==2:
        simulate(sys.argv[1])
    else:
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(subprocess.run,[sys.executable,__file__,w],check=True) for w in worlds]
            for job in jobs:
                job.result()
