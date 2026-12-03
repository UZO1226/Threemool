"""Replay the same neutral states with measured-quality and quality-free share forecasts."""
import os
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1147'))
from predict_shares import base,masked,TIMES
from review_inputs import refit_without_state

RAW=Path(os.getenv('E1148_OUT',base.ROOT/'e1148'))
SOURCE=base.ROOT/'e1147'
MODES=('measured','omit')


def prepare():
    env,_,_=base.setup()
    with np.load(SOURCE/'predictions.npz') as z:
        days=z['day']
        forecasts,_=refit_without_state(env,days)
        assert forecasts.shape==z['forest'].shape and forecasts.min()>=0
        np.testing.assert_allclose(forecasts.sum(-1),1,atol=1e-8,rtol=0)
    RAW.mkdir(parents=True,exist_ok=True)
    temp=RAW/'omit.part.npz'
    np.savez_compressed(temp,day=days,forecast=forecasts)
    temp.replace(RAW/'omit.npz')


def score(env,ids,cal,paths,model,fb,floor):
    t=env.t
    branch=masked.prepare_branch(env,ids,'persist',cal)
    branch.x['frac'][:,t:t+12]=paths
    np.testing.assert_array_equal(branch.x['frac'][:,t+12:],
                                  np.broadcast_to(env.x['frac'][ids,t-1:t],branch.x['frac'][:,t+12:].shape))
    return base.forecast(branch,np.arange(len(ids)),[model],fb,floor)[1]


def run(fit):
    env,floor,fb=base.setup()
    model,digest=base.REF.load_dynamics(env,fit)
    cal=masked.Calendar(env)
    env.reset([(d,m) for d in cal.days for m in cal.members])
    ids=np.arange(len(env.state))
    probes=np.array([12*4,40*4+1,72*4+3])
    with np.load(SOURCE/'predictions.npz') as z,np.load(RAW/'omit.npz') as h,np.load(SOURCE/f'fit_{fit}.npz') as prev:
        for archive in (z,h,prev):
            np.testing.assert_array_equal(archive['day'],cal.days)
        assert prev['digest'].item()==digest
        paths=np.stack([z['forest'],h['forecast']])
        sim=z['paths'].reshape(324,6,12,5)
        state=z['state'].reshape(324,6,5)
        previous=prev['scores']
    scores=[]
    for j,t in enumerate(TIMES):
        for _ in range(12):
            base.advance(env,fb,1.,floor)
        assert env.t==t
        np.testing.assert_array_equal(env.obs()[:,:5],state[:,j])
        check=score(env,probes,cal,sim[probes,j],model,fb,floor)
        np.testing.assert_allclose(check,previous[j,probes],atol=1e-12,rtol=0)
        scores.append([score(env,ids,cal,p[:,j].repeat(4,axis=0),model,fb,floor) for p in paths])
    tmp=RAW/f'fit_{fit}.part.npz'
    np.savez_compressed(tmp,day=cal.days,modes=MODES,scores=scores,digest=digest)
    tmp.replace(RAW/f'fit_{fit}.npz')
    print('completed',fit,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    else:
        fit=int(sys.argv[1])
        assert fit in base.OLD
        run(fit)
