"""Record neutral delivered air and replay factual and alternate recorded zone flows."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1122'))
from replay import START, base, periods, verify_inputs

OUT=Path(os.environ.get('E1123_OUT',base.ROOT/'e1123'))
SOURCE=base.ROOT/'e1122'


def run(fit,smoke=False):
    _,_,daily,floor=base.T.base.world('raw')
    dyn,digest=base.load_dynamics(daily,fit)
    fb=joblib.load(base.ROOT/'e225/feedback.joblib')
    groups=periods()
    verify_inputs(daily,np.concatenate(list(groups.values())))
    OUT.mkdir(exist_ok=True,parents=True)
    for name,days in groups.items():
        count=2 if smoke else len(days)
        active=np.arange(count)
        shifts=np.array([0,len(days)//4,len(days)//2,3*len(days)//4])
        donors=(active[None,:]+shifts[:,None])%len(days)
        dates=days[active]
        n=count*5
        zair=np.stack([daily.day_data[d]['zone'] for d in days])
        env=type(daily)(daily.day_data,dyn)
        eps=[(d,m) for d in dates for m in range(5)]
        air=[];pred=[];neu=[];inflow=[]
        for start in START:
            env.reset(eps)
            env.t=start
            env.state=env.x['state'][:,start].copy()
            env.prev_zone=env.x['zone'][:,start-1].copy()
            env.prev_air=env.x['air'][:,start-1].copy()
            inflow.append(env.x['exo'][::5,start,0])
            state=np.tile(env.state,(4,1))
            prev=np.tile(env.prev_zone,(4,1))
            members=np.tile(env.member,4)
            q=[];y=[];b=[]
            for t in range(start,start+12):
                zones=np.repeat(zair[donors,t],5,axis=1).reshape(4*n,5)
                state=dyn.step(state,np.tile(env.x['exo'][:,t],(4,1)),zones,prev,members)
                prev=zones
                _,reading=base.T.p.advance(env,fb,1.,floor)
                q.append(reading[:,0].reshape(count,5))
                b.append(reading[:,1].reshape(count,5))
                y.append(state[:,0].reshape(4,count,5))
            air.append(np.stack(q,-1));neu.append(np.stack(b,-1));pred.append(np.stack(y,-1))
        air=np.stack(air,1);neu=np.stack(neu,1);pred=np.stack(pred,2)
        with np.load(SOURCE/f'{name}_{fit}.npz') as z:
            assert z['digest'].item()==digest
            np.testing.assert_array_equal(z['day'][:count],dates)
            np.testing.assert_array_equal(z['neutral'][:count,:,:,:12],neu)
            np.testing.assert_array_equal(z['recorded'][:count,:,:,:12],pred[0])
        assert np.all(air>=0) and np.isfinite(pred).all()
        if not smoke:
            np.savez_compressed(OUT/f'{name}_{fit}.npz',day=dates,shift=shifts,fit=fit,digest=digest,
                                neutral_air=air,paths=pred,inflow=np.stack(inflow,1))
        print(name,fit,count,'exact',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('fit',type=int,choices=base.FITS)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    run(args.fit,args.smoke)
