"""Apply the current NH4-band flow floor only inside selected windows."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e1121"))
import allocation as prior

base = prior.base
feedback = base.T.p.base.f
OUT = Path(os.environ.get("E1126_OUT",base.ROOT/"e1126"))
RULES = [("B",0,True)] + [(a,q,last) for a in ("N","L") for last in (False,True) for q in prior.QUANTILES]


def longest(mask):
    length = np.zeros(mask.shape[:-1],dtype=int)
    peak = length.copy()
    for step in np.moveaxis(mask,-1,0):
        length = (length + 1) * step
        peak = np.maximum(peak,length)
    return peak


def check_floor(floor):
    splits,records = feedback.dataset(base.ROOT)
    days = splits["train"]
    assert len(days)==108
    nh = np.stack([records[d]["state"][:,0] for d in days])
    flow = np.stack([records[d]["air"] for d in days])
    band = np.digitize(nh,feedback.BINS,right=True)
    minima = np.array([flow[band==i].min() for i in range(len(floor))])
    np.testing.assert_allclose(floor,[np.quantile(flow[band==i],.05) for i in range(len(floor))],rtol=0,atol=1e-10)
    return minima, longest(flow[:,:95] <= floor[band[:,:95]]+1e-8)


def run(fit,smoke):
    with np.load(base.OUT/"calibration.npz") as ref, np.load(prior.OUT/"cutoffs.npz") as cut:
        nh_reference,cutoffs = ref["nh4"],cut["nh4"]
    arm,quant,last = map(np.array,zip(*RULES))
    for period in base.CONDITIONS:
        with np.load(prior.OUT/f"{period}_{fit}.npz") as old:
            days = old["day"][:2] if smoke else old["day"]
            n = len(days)*5
            env,floor,digest,model,obs = prior.start(fit,days,range(5),len(RULES))
            assert digest==old["digest"].item()
            minima,observed_runs = check_floor(floor)
            shape = (len(RULES),n,95)
            trace = np.empty((*shape,3))
            bounds,neutral = np.empty(shape),np.empty(shape)
            actions = np.zeros((*shape[:2],7),dtype=bool)
            for t in range(95):
                stage = t//12
                if t%12==0:
                    use = np.zeros(shape[:2],dtype=bool)
                    if 1<=stage<=6:
                        scores = base.percentile(nh_reference[stage-1],obs[:,0]).reshape(shape[:2])
                        for i,(a,q,allow) in enumerate(RULES):
                            if a!="B" and (allow or stage!=6):
                                use[i] = scores[i] <= cutoffs[prior.QUANTILES.index(q),stage-1]
                        actions[:,:,stage] = use
                band = np.searchsorted(feedback.BINS,env.state[:,0].astype(np.float32))
                bound = floor[band].reshape(shape[:2])
                pred = model.predict(feedback.features(env.state,env.x["exo"][:,t])).reshape(shape[:2])
                nom = np.clip(np.maximum(pred,bound),0,9000)
                cut10 = np.maximum(.9*nom,np.clip(np.maximum(.9*pred,bound),0,9000))
                request = np.where(use,np.where(arm[:,None]=="L",bound,cut10),nom)
                obs,_,_,_,info = env.step(feedback.park.air_to_action(request.ravel()))
                delivered = info["air"].reshape(shape[:2])
                np.testing.assert_allclose(request,delivered,rtol=0,atol=1e-8)
                assert (delivered >= minima[band].reshape(shape[:2])-1e-8).all()
                mask = use & (arm[:,None]=="L")
                np.testing.assert_allclose(delivered[mask],bound[mask],rtol=0,atol=1e-8)
                trace[:,:,t] = np.column_stack((info["air"],env.state[:,0],env.state[:,2:].max(1))).reshape(*shape[:2],3)
                bounds[:,:,t],neutral[:,:,t] = bound,nom
            old_trace,old_act=old["trace"],old["actions"]
            for i,(a,q,allow) in enumerate(RULES):
                if a=="L":continue
                ix = 0 if a=="B" else np.flatnonzero((old["arm"]=="N")&(old["q"]==q)&(old["last"]==allow)).item()
                np.testing.assert_array_equal(trace[i],old_trace[ix,:n])
                np.testing.assert_array_equal(actions[i],old_act[ix,:n])
            assert np.isfinite(trace).all()
            if not smoke:
                OUT.mkdir(parents=True,exist_ok=True)
                temp = OUT/f"{period}_{fit}.part.npz"
                np.savez_compressed(temp,day=days,fit=fit,digest=digest,trace=trace,actions=actions,
                    arm=arm,q=quant,last=last,bound=bounds,neutral=neutral,floor=floor,minima=minima,
                    record_longest=observed_runs)
                temp.replace(OUT/f"{period}_{fit}.npz")
        print(period,fit,n,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fit",type=int,choices=prior.FITS)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    run(args.fit,args.smoke)
