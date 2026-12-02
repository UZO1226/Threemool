"""Replay the archived branches and record delivered air and violation minutes."""
from copy import copy
from pathlib import Path
import sys

import joblib
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1113'))
from refit_paths import FITS, CONDITIONS, SOURCE, ROOT, T, evaluation, load_dynamics

OUT=ROOT/'e1115'


def replay(seed,smoke=False):
    assert seed in FITS
    OUT.mkdir(exist_ok=True)
    _,_,env,floor=T.base.world('raw')
    dyn,digest=load_dynamics(env,seed)
    evaluation.reuse_identical_predictions(env)
    feedback=joblib.load(ROOT/'e225/feedback.joblib')
    for cond in CONDITIONS:
        with np.load(ROOT/f'e1113/{cond}_{seed}.npz') as prior:
            assert digest==prior['sha256'].item()
            dates=prior['day'][:2] if smoke else prior['day']
            episodes=[(d,m) for d in dates for m in range(5)]
            n=len(episodes)
            env.reset(episodes*2)
            # Pre-fork air is common and copied from the original neutral prefix.
            air=np.empty((2,n,7,95))
            minutes=np.zeros((n,7,2))
            with np.load(SOURCE/f'{cond}.npz') as z:
                archive_state=z['state'][:n]
            for j in range(7):
                start=12*j
                assert env.t==start
                np.testing.assert_array_equal(env.obs()[:n],archive_state[:,j,:11])
                fork=copy(env)
                fork.dyn=dyn
                nhdiff=np.zeros((n,95))
                for t in range(start,95):
                    scale=np.repeat([.9,1.],n) if t<start+12 else 1.
                    _,values=T.p.advance(fork,feedback,scale,floor)
                    cut,neutral=np.split(values,2)
                    air[:,:,j,t]=np.stack([cut[:,0],neutral[:,0]])
                    nhdiff[:,t]=cut[:,1]-neutral[:,1]
                    thresholds=np.array([4.,2.])
                    minutes[:,j]+=15*((cut[:,1:]>thresholds).astype(int)-(neutral[:,1:]>thresholds))
                np.testing.assert_array_equal(nhdiff,prior['trace'][:n,j])
                assert env.t==start
                for t in range(start,start+12):
                    _,v=T.p.advance(env,feedback,1.,floor)
                    air[:,:,j+1:,t]=v[None,:n,0,None]
            assert np.isfinite(air).all() and (air>=0).all()
            if not smoke:
                tmp=OUT/f'{cond}_{seed}.part.npz'
                np.savez_compressed(tmp,air=air,minutes=minutes,day=dates,member=np.arange(5),sha256=digest)
                tmp.replace(OUT/f'{cond}_{seed}.npz')
            print(cond,seed,n,'exact NH4 replay',flush=True)


if __name__=='__main__':
    replay(int(sys.argv[1]),'--smoke' in sys.argv)
