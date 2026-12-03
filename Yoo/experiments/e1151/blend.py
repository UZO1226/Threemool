"""Run the frozen percentile blend on its own successive simulated states."""
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1135'))
import masked
base = masked.base
ROOT = base.ROOT
RAW = Path(os.getenv('E1151_OUT',ROOT/'e1151'))
PERIODS = ('held','dev_raw')
FITS = base.previous.prev.SEEDS
QS = np.asarray(base.QS)
percentile = base.REF.percentile


def save(name, **data):
    RAW.mkdir(exist_ok=True,parents=True)
    tmp=RAW/(name+'.part.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(RAW/(name+'.npz'))


def calibrate():
    with np.load(ROOT/'e1112/train.npz') as z:
        day=z['day']
        nh=z['state'][:,1:,0].T
    panels=[]
    for fit in base.OLD:
        with np.load(ROOT/f'e1135/train_{fit}.npz') as z:
            np.testing.assert_array_equal(day,z['day'])
            column=np.flatnonzero(z['modes']=='persist').item()
            panels.append(z['scores'][:,column])
    look=np.mean(panels,axis=0)
    assert look.shape==nh.shape==(6,324)
    history=np.sort(look,axis=1)
    level=np.sort(nh,axis=1)
    with np.load(base.REF.OUT/'calibration.npz') as z:
        np.testing.assert_array_equal(z['nh4'],level)
    mixed=np.stack([(percentile(level[j],nh[j])+percentile(history[j],look[j]))/2 for j in range(6)])
    cuts=np.quantile(mixed,QS/100,axis=1)
    save('thresholds',day=day,level=level,history=history,cuts=cuts,q=QS)


def evaluate(fit, period):
    env,floor,controller=base.setup()
    calendar=masked.Calendar(env)
    models=[base.REF.load_dynamics(env,i)[0] for i in base.OLD]
    env.dyn,digest=base.previous.dynamics(env,fit)
    with np.load(RAW/'thresholds.npz') as ref:
        level,history,cuts=(ref[k] for k in ('level','history','cuts'))
        np.testing.assert_array_equal(ref['day'],calendar.days)
    with np.load(ROOT/f'e1139/{period}_{fit}.npz') as old:
        days=old['day']
        assert len(days)==27 and days[0]>calendar.days[-1] and old['digest'].item()==digest
        baseline=old['trace'][0,:,:12]
    episodes=[(d,m) for d in days for m in range(5)]
    n=len(episodes)
    obs=env.reset(episodes*len(QS))
    actions=np.zeros((len(QS),n,6),bool)
    signals=np.empty_like(actions,dtype=float)
    scores=np.empty_like(signals)
    trace=np.empty((len(QS),n,95,3))
    for step in range(95):
        j=step//12-1
        if 0<=j<6 and step%12==0:
            if j==0:
                for path in trace[:,:,:12]:
                    np.testing.assert_array_equal(path,baseline)
            key=np.column_stack([np.tile(np.arange(n),len(QS)),env.state,env.prev_air,env.prev_zone])
            _,indices,inverse=np.unique(key,axis=0,return_index=True,return_inverse=True)
            look=masked.daily_score(env,indices,'persist',calendar,models,controller,floor)
            signal=look[inverse]
            mixed=(percentile(level[j],obs[:,0])+percentile(history[j],signal))/2
            scores[:,:,j]=mixed.reshape(len(QS),n)
            signals[:,:,j]=signal.reshape(len(QS),n)
            actions[:,:,j]=scores[:,:,j]<=cuts[:,j,None]
            print('decision',fit,period,j+1,flush=True)
        scale=np.where(actions[:,:,j].ravel(),.9,1.) if 0<=j<6 else 1.
        obs,v=base.advance(env,controller,scale,floor)
        trace[:,:,step]=v.reshape(len(QS),n,3)
    assert np.isfinite(trace).all() and np.isfinite(signals).all()
    save(f'{period}_{fit}',day=days,q=QS,digest=digest,actions=actions,signals=signals,scores=scores,
         trace=trace,metrics=base.REF.metrics(trace))


if __name__=='__main__':
    if sys.argv[1]=='calibrate':
        calibrate()
    else:
        seed,period=int(sys.argv[1]),sys.argv[2]
        assert seed in FITS and period in PERIODS
        evaluate(seed,period)
