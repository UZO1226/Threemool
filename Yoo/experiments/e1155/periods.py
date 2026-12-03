"""뒤 두 개발 기간의 중립 상태 및 같은 창의 감량 반응을 재생한다."""
from pathlib import Path
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1151'))
import blend
base=blend.base
ROOT=blend.ROOT
FITS=blend.FITS
PERIODS=blend.PERIODS
OUT=Path(os.getenv('E1155_OUT',ROOT/'e1155'))
TABLES=Path(os.getenv('E1155_TABLES',HERE))

def evaluate(fit,period):
    env,floor,fb=base.setup()
    cal=blend.masked.Calendar(env)
    models=[base.REF.load_dynamics(env,seed)[0] for seed in base.OLD]
    env.dyn,digest=base.previous.dynamics(env,fit)
    with np.load(ROOT/f'e1139/{period}_{fit}.npz') as z:
        days=z['day']
        assert digest==z['digest'].item()
        baseline=z['trace'][np.flatnonzero(z['arm']=='B').item()]
    with np.load(ROOT/f'e1151/{period}_{fit}.npz') as z:
        np.testing.assert_array_equal(days,z['day'])
        assert digest==z['digest'].item()
        actions,old_scores=z['actions'],z['scores']
    with np.load(ROOT/'e1151/thresholds.npz') as z:
        level_ref,look_ref=z['level'],z['history']
        np.testing.assert_array_equal(cal.days,z['day'])
    n=len(days)*5
    episodes=[(d,m) for d in days for m in range(5)]
    obs=env.reset(episodes*7)
    traces=np.empty((7,n,95,3))
    scores=np.empty((3,6,n))
    arms=np.arange(7)
    for t in range(95):
        window=t//12-1
        if 0<=window<6 and t%12==0:
            look=blend.masked.daily_score(env,np.arange(n),'persist',cal,models,fb,floor)
            level=obs[:n,0]
            pct=blend.percentile(level_ref[window],level)
            mix=(pct+blend.percentile(look_ref[window],look))/2
            scores[:,window]=[level,pct,mix]
            q,p=np.nonzero(~actions[:,:,:window].any(-1))
            np.testing.assert_allclose(mix[p],old_scores[q,p,window],rtol=0,atol=1e-13)
        scale=np.repeat(np.where(arms==window+1,.9,1.),n) if 0<=window<6 else 1.
        obs,values=base.advance(env,fb,scale,floor)
        traces[:,:,t]=values.reshape(7,n,3)
    np.testing.assert_array_equal(baseline,traces[0])
    metric=base.REF.metrics(traces)[:,:,1]
    target=(metric[1:]-metric[0]).reshape(6,27,5)
    assert np.isfinite(scores).all() and np.isfinite(target).all()
    OUT.mkdir(parents=True,exist_ok=True)
    tmp=OUT/f'{period}_{fit}.part.npz'
    np.savez_compressed(tmp,day=days,score=scores.reshape(3,6,27,5),target=target,
                        nh=traces[:,:,:,1],digest=digest)
    tmp.replace(OUT/f'{period}_{fit}.npz')
    print(period,fit,flush=True)

if __name__=='__main__':
    fit,period=int(sys.argv[1]),sys.argv[2]
    assert fit in FITS and period in PERIODS
    evaluate(fit,period)
