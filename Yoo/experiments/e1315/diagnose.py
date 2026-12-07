"""Replay both archived commands from every e1314 P4 intervention."""
import argparse
from pathlib import Path
import os
import sys

import numpy as np

from candidates import menu
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e1287'))
from replay import Dynamics, models, root

out = Path(os.getenv('E1315_OUT', root / 'e1315'))


def rollout(model, factual, logged, exo, flows, start, prior, day, member, time,
            action, recorded_inputs, add_residual):
    state = start.copy()
    old = prior.copy()
    cost = np.zeros((len(day), 2), dtype=np.int8)
    for offset in range(4):
        keep = np.flatnonzero(time + offset < 95)
        d, t, m = day[keep], time[keep], member[keep]
        future = t + offset
        source = future if recorded_inputs else t
        flow = flows[action[keep] if offset == 0 else 0, d, source]
        if len(keep) == 0:
            break
        pred = model.step(state[keep], exo[d, source], flow, old[keep], m)
        if add_residual:
            pred = np.maximum(0, logged[d, future+1] + (pred - factual[d, m, future]))
        state[keep] = pred
        old[keep] = flow
        cost[keep, 0] += pred[:, 0] > 4
        cost[keep, 1] += pred[:, 2:].max(axis=1) > 2
    return cost


def run(name, smoke):
    with np.load(root/'e1287/inputs.npz') as z:
        days, blocks, logged, exo, zone = [z[k] for k in ('days','blocks','state','exo','zone')]
    with np.load(root/f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'], days)
        flows = np.stack([.982*zone[:,:95], *menu(zone[:,:95], *z['flows'][2:4])])
    with np.load(root/f'e1314/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'], days)
        cmd, path = z['choice'][0], z['states'][0]
        day, held, time = np.nonzero(cmd)
        if smoke:
            sample = np.unique(np.linspace(0,len(day)-1,15,dtype=int))
            day,held,time = day[sample],held[sample],time[sample]
        chosen = cmd[day,held,time]
        before = np.maximum(0, time-1)
        prior = np.where((time==0)[:,None], zone[day,0], flows[cmd[day,held,before], day,before])
        state = np.where((time==0)[:,None], logged[day,0], path[day,held,before])
        predicted = z['costs'][0,day,held,time]
        expected = predicted[np.arange(len(day))[:,None], np.column_stack([np.zeros_like(chosen),chosen])]
        realized = z['realized'][0,day,held,time]
    # First axis varies member set, then input path, residual, event, action, metric.
    costs = np.empty((3,2,2,len(day),2,2),dtype=np.int16)
    for group, model_name in enumerate(('mapped',name,'mapped')):
        dyn = Dynamics(models[model_name])
        with np.load(root/f'e1287/{model_name}.npz') as z:
            np.testing.assert_array_equal(z['days'], days)
            factual = z['factual']
        members = held[:,None]
        if group == 0:
            members = np.arange(4)[None,:] + (np.arange(4)[None,:] >= held[:,None])
        n = members.shape[1]
        case,arm,j = np.indices((len(day),2,n)).reshape(3,-1)
        action = np.where(arm, chosen[case], 0)
        for inputs in range(2):
            for residual in range(2):
                result = rollout(dyn,factual,logged,exo,flows,state[case],prior[case],day[case],
                                 members[case,j],time[case],action,inputs,residual)
                costs[group,inputs,residual] = result.reshape(len(day),2,n,2).sum(axis=2)
    np.testing.assert_array_equal(costs[0,0,0], expected)
    np.testing.assert_array_equal(costs[1,1,1], realized)
    if name == 'mapped':
        np.testing.assert_array_equal(costs[1], costs[2])
    print(name, len(day), 'events. Both archive endpoints passed.', flush=True)
    if not smoke:
        with (out/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,days=days,blocks=blocks,day=day,held=held,time=time,chosen=chosen,costs=costs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model',choices=models)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.model,args.smoke)
