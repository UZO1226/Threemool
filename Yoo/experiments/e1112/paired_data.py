"""Recorded inflows, paired simulator runs from the same neutral trajectory."""
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1107'))
from data import CONDITIONS, ROOT, T, evaluation, simulate

OUT = ROOT/'e1112'
SOURCE = ROOT/'e1107'


def branches(env,model,floor,days,members):
    pairs = [(d,m) for d in days for m in members]
    plans = np.ones((8,len(pairs),7),int)
    for j in range(7):
        plans[j,:,j] = 0
    states,trace = simulate(env,model,floor,pairs,plans)
    difference = trace[:-1]-trace[-1:]
    for j in range(1,7):
        np.testing.assert_array_equal(difference[j,:,:12*j],0)
    local = np.stack([difference[j,:,12*j:12*(j+1)].mean(-1) for j in range(7)],axis=1)
    return dict(state=states[:,:7],trace=trace,local=local,daily=5*difference.mean(-1).T)


def main():
    OUT.mkdir(exist_ok=True)
    tr,_,env,floor = T.base.world('raw')
    evaluation.reuse_identical_predictions(env)
    model = joblib.load(ROOT/'e225/feedback.joblib')
    with np.load(SOURCE/'held.npz') as z:
        replay = branches(env,model,floor,z['day'],z['member'])
        for k,a in replay.items():
            np.testing.assert_array_equal(a,z[k])
    days = np.array(tr[:81])
    members = np.arange(4)
    for c in CONDITIONS:
        with np.load(SOURCE/f'{c}.npz') as z:
            assert not set(days)&set(z['day'])
    train = branches(env,model,floor,days,members)
    with np.load(ROOT/'e241/raw_train_neutral.npz') as z:
        ix = np.flatnonzero(np.isin(z['day'],days)&(z['member']<4))
        np.testing.assert_array_equal(z['day'][ix],np.repeat(days,4))
        np.testing.assert_array_equal(z['member'][ix],np.tile(members,81))
        np.testing.assert_allclose(train['state'],z['obs'][ix],rtol=0,atol=1e-7)
        np.testing.assert_allclose(train['trace'][-1],z['main'][ix,:,1],rtol=0,atol=1e-8)
        br=z['branches'][ix]
        np.testing.assert_allclose(train['local'],(br[:,:,1,:,1]-br[:,:,0,:,1]).mean(-1),rtol=0,atol=1e-8)
    tmp=OUT/'train.part.npz'
    np.savez_compressed(tmp,day=days,member=members,**train)
    tmp.replace(OUT/'train.npz')
    print('Held 27-day replay exact; training trajectories, pairs, prefixes and 1944 included examples verified.',flush=True)


if __name__=='__main__':
    main()
