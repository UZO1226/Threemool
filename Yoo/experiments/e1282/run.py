"""Forecast with historical flow paths selected using only pre-origin measurements."""
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'e1281'))
from forecast import experiment, load_days, prep, root
from score import events

out = Path(os.environ.get('E1282_OUT', root/'e1282'))


def neighbors(archive, history, scale):
    """At each origin rank archive days by summed normalized channel RMS."""
    distances = np.sqrt(np.mean((archive-history[:,None])**2,axis=2))/scale
    return np.argsort(distances.sum(axis=-1),axis=1,kind='stable')[:,:5]


def simulate(engine, initial, previous, ext, future):
    # future is origin x historical path x horizon x zone.
    origins, count = future.shape[:2]
    def expand(v):
        return np.repeat(v.reshape(-1,v.shape[-1]),5,axis=0)
    def across(v):
        return np.repeat(v[:,None],count,axis=1)
    state = expand(across(initial))
    prev = expand(across(previous))
    ids = np.tile(np.arange(5),origins*count)
    trace = []
    for k in range(12):
        flow = expand(future[:,:,k])
        state = engine.step(state,expand(across(ext[:,k])),flow,prev,ids)
        trace.append(state.reshape(origins,count,5,5).copy())
        prev = flow
    return np.stack(trace,axis=3)


def main(smoke):
    manifest = json.loads((prep/'manifest.json').read_text())
    for f in ('surrogate.pkl','data.pkl'):
        assert hashlib.sha256((prep/f).read_bytes()).hexdigest()==manifest['hashes'][f]
    _,records = load_days(prep/'data.pkl')
    with np.load(root/'e1260/locked.npz') as z:
        lib = np.intersect1d(z['days'],manifest['train'])
    with np.load(root/'e1281/forecasts.npz') as z:
        days, starts, blocks = z['days'], z['starts'], z['blocks']
        if smoke:
            days, starts, blocks = days[:1], starts[:1], blocks[:1]
        original = z['paths'][0,:len(days),:len(starts)].reshape(-1,5,12,5)
        truth = z['truth'][:len(days)]
    assert len(lib)==84 and max(lib)<min(days)
    zones = np.stack([records[d]['zone'] for d in days])
    exo = np.stack([records[d]['exo'] for d in days])
    archive = np.stack([records[d]['zone'] for d in lib])
    state_archive = np.stack([records[d]['state'] for d in lib])
    d,t = np.repeat(np.arange(len(days)),len(starts)),np.tile(starts,len(days))
    origin = np.arange(len(t))
    past = t[:,None]+np.arange(-4,0)
    leads = t[:,None]+np.arange(12)
    bank = archive[:,past].transpose(1,0,2,3)
    scale = archive.std(axis=(0,1))
    assert (scale>0).all()
    history = zones[d[:,None],past]
    selected = neighbors(bank,history,scale)
    manual = [sum(np.linalg.norm(day[:,j]-history[0,:,j])/(2*scale[j]) for j in range(5)) for day in bank[0]]
    np.testing.assert_array_equal(selected[0],sorted(range(len(lib)),key=lambda i: (manual[i],i))[:5])
    uniform = np.broadcast_to(((np.arange(5)+.5)*len(lib)/5).astype(int),selected.shape)
    prev = zones[d,t-1]
    ext = np.repeat(exo[d,t-1,None],12,axis=1)
    ext[...,2:4] = exo[d[:,None],leads,2:4]
    initial = truth[d,t]
    engine = experiment.fast.FastDynamics(prep/'surrogate.pkl')
    fixed = np.broadcast_to(prev[:,None,None,:],(len(d),1,12,5))
    np.testing.assert_allclose(simulate(engine,initial,prev,ext,fixed)[:,0],original,atol=1e-9,rtol=0)
    paths, flows = [], []
    for ids in [selected,uniform]:
        schedules = archive[ids[:,:,None],leads[:,None,:]]
        pred = simulate(engine,initial,prev,ext,schedules)
        slow = experiment.fast.Dynamics(prep/'surrogate.pkl')
        state, previous = initial[:1],prev[:1]
        for k in range(12):
            flow = schedules[0,0,k:k+1]
            state = slow.step(state,ext[0,k:k+1],flow,previous,np.array([0]))
            np.testing.assert_allclose(state[0],pred[0,0,0,k],atol=1e-9,rtol=0)
            previous = flow
        paths.append(pred)
        flows.append(schedules)
    if smoke:
        print('Single origin, ranks, two scalar paths and constant-flow replay passed.')
        return
    target = truth[d[:,None],leads+1]
    freq = events(state_archive[:,leads+1]).mean(axis=0)
    assert np.isfinite(paths).all()
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'records.npz',days=days,starts=starts,blocks=blocks,library=lib,
                        selected=selected,uniform=uniform,paths=paths,schedules=flows,
                        target=target,history_freq=freq,initial=initial,previous=prev,
                        actual_flow=zones[d[:,None],leads],p_path=original)
    print(len(days),'dates;',len(t),'origins; full constant path matches e1281 P.')


if __name__=='__main__':
    main(sys.argv[1:]==['smoke'])
