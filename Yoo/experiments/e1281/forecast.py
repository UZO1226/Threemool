"""Issue independent measured-origin forecasts with two switches for future inputs."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'e1272'))
from replay import experiment, observations, root
from darrow_env import load_days

prep = root/'e139/main/prefix108/prepared'
out = Path(os.environ.get('E1281_OUT', root/'e1281'))
starts = np.arange(12,73,12)
arms = ('P','air','exo','both')


def predict(dyn, states, zones, exo, future_air, future_exo, members):
    # Shapes are date, origin, member, channel. One step shared by the batch.
    count = len(members)
    shape = (len(states),len(starts),count,5)
    def expand(inputs):
        return np.repeat(inputs.reshape(-1,inputs.shape[-1]),count,axis=0)
    ids = np.tile(members,len(states)*len(starts))
    current = expand(states[:,starts])
    previous = expand(zones[:,starts-1])
    path = []
    for k in range(12):
        t = starts+k
        flow = expand(zones[:,t]) if future_air else previous
        external = exo[:,t if future_exo else starts-1].copy()
        external[:,:,2:4] = exo[:,t,2:4]
        current = dyn.step(current,expand(external),flow,previous,ids)
        path.append(current.reshape(shape).copy())
        previous = flow
    return np.stack(path,axis=3)


def main():
    manifest = json.loads((prep/'manifest.json').read_text())
    for f in ('data.pkl','surrogate.pkl'):
        assert hashlib.sha256((prep/f).read_bytes()).hexdigest()==manifest['hashes'][f]
    splits, records = load_days(prep/'data.pkl')
    assert splits['train']==manifest['train'] and splits['val']==manifest['val']
    with np.load(root/'e1260/locked.npz') as z:
        selected = np.isin(z['days'][23:],splits['val'])
        days, blocks = z['days'][23:][selected], z['blocks'][23:][selected]
    assert len(days)==29 and min(days)>max(splits['train']) and len(splits['train'])==108
    zones, states, exo = observations(days,records)
    angle = 2*np.pi*(12+15*np.arange(96))/1440
    np.testing.assert_allclose(exo[:,:,2:4],np.tile(np.stack([np.sin(angle),np.cos(angle)],axis=-1),(len(days),1,1)),atol=1e-12)
    model = prep/'surrogate.pkl'
    engine = experiment.fast.FastDynamics(model)
    slow = experiment.fast.Dynamics(model)
    paths = []
    for a in arms:
        air,other = a in ('air','both'), a in ('exo','both')
        pred = predict(engine,states,zones,exo,air,other,np.arange(5))
        state = states[0,12:13]
        previous = zones[0,11:12]
        for k in range(12):
            t = 12+k
            flow = zones[0,[t if air else 11]]
            ext = exo[0,[t if other else 11]].copy()
            ext[:,2:4] = [np.sin(angle[t]),np.cos(angle[t])]
            state = slow.step(state,ext,flow,previous,np.array([0]))
            np.testing.assert_allclose(state[0],pred[0,0,0,k],atol=1e-9,rtol=0)
            previous = flow
        paths.append(pred)
    assert np.isfinite(paths).all()
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'forecasts.npz',days=days,blocks=blocks,starts=starts,arms=arms,
                        paths=np.stack(paths),truth=states)
    print(len(days),'dates from',days[0],'through',days[-1],'; 4 scalar reference checks passed')


if __name__=='__main__':
    main()
