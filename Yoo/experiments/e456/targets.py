"""Replace individual physical action contrasts with their full-horizon truths."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e453"))
import components as prior

stable,direct,planner,model,effect=prior.stable,prior.direct,prior.planner,prior.model,prior.effect
PROJECT="e456_physical_target_information"
BITS=(np.arange(16)[:,None] & (1<<np.arange(4)))!=0


def choices(estimated,actual):
    d=np.stack([a for a,v in estimated])
    truth=np.stack([a for a,v in actual])
    different=np.where(BITS[:,None,None,None,:],truth-truth[:,:1],d-d[:,:1])
    out=[]
    for exact,ref in enumerate((d,truth)):
        volume=np.stack([v for a,v in (actual if exact else estimated)])
        values=ref[None,:,:1]+different
        # Preserve original rounding at coordinates where both terms come from one array.
        values=np.where((BITS==bool(exact))[:,None,None,None,:],ref[None],values)
        np.testing.assert_array_equal(values[:,:,0],np.broadcast_to(ref[:,0],values[:,:,0].shape))
        values[...,0]*=100/volume[None,:,None,:]
        norm=(values-stable.LIMIT)/stable.UNIT
        n,h,k,p,c=norm.shape
        violation,air=direct.scores(norm.swapaxes(1,2).reshape(n,k,h*p,c))
        tie=violation==violation.min(1,keepdims=True)
        out.append(direct.IDS[np.where(tie,air,np.inf).argmin(1)])
    return np.stack(out)


def run(root,seed,smoke):
    banks=[model.build(planner.expanded.load(root,seed,w)) for w in stable.WORLDS]
    folder=f"s{seed}"
    water=pd.read_csv(root/model.PROJECT/folder/"water.csv",float_precision="round_trip").set_index(
        ["stage","world","day","member","bit"]).sort_index()
    saved=pd.read_csv(root/prior.PROJECT/folder/"choices.csv").set_index(["stage","world","mode","day","member"]).sort_index()
    metrics=[]
    dest=root/PROJECT/folder
    dest.mkdir(exist_ok=True,parents=True)
    for stage in stable.STAGES:
        cases=[planner.prior.load(root,seed,stage,w) for w in stable.WORLDS]
        samples=[direct.extract(c) for c in cases]
        dates=samples[0].days
        np.testing.assert_array_equal(dates,samples[1].days)
        blocked=np.unique(np.r_[dates-1,dates,dates+1])
        eligible={day:[np.flatnonzero((b.day+1<day)&~np.isin(b.day,blocked)) for b in banks] for day in np.unique(dates)}
        for w,case in zip(stable.WORLDS,cases):
            cell=stable.load(root,seed,stage,w)
            n=len(dates)
            ids=np.zeros((2,16,n),int)
            for r in np.flatnonzero(case.code):
                keep=eligible[dates[r]]
                if not all(len(k) for k in keep):
                    continue
                obs=water.loc[stage,w,case.day[r],case.member[r]]
                pred=obs[["projected_nh","projected_do"]].to_numpy()
                x=cell.inputs[r]
                step=14+6*((case.code[r]-1)//3)
                flow=case.actions[0,r,:2]
                np.testing.assert_array_equal(obs.flow.to_numpy(),flow)
                q=np.column_stack((np.broadcast_to(x,(2,6)),[step,step],flow,pred-x[3:5]))
                cost=model.immediate(flow,pred)
                est=[effect.estimate(b,k,q,cost,"anchored") for b,k in zip(banks,keep)]
                real=[(s.outcomes[r]-s.neutral[r,None],s.neutral[r,:,0]) for s in samples]
                ids[:,:,r]=choices(est,real)
                if smoke:
                    for bits in (1,6,7,8):
                        for exact in (0,1):
                            options=[]
                            for (d,vol),(truth,base) in zip(est,real):
                                v=d.copy() if not exact else truth.copy()
                                for j in range(4):
                                    src=truth if BITS[bits,j] else d
                                    if BITS[bits,j]!=bool(exact):
                                        v[...,j]=v[:1,:,j]+(src[...,j]-src[:1,:,j])
                                options.append((v,base if exact else vol))
                            assert prior.choose(options)==ids[exact,bits,r]
            for exact,bits,mode in ((0,0,"estimated"),(1,0,"anchor"),(0,15,"contrast"),(1,15,"both")):
                index=[(stage,w,mode,d,m) for d,m in zip(case.day,case.member)]
                np.testing.assert_array_equal(ids[exact,bits],saved.loc[index,"mask"].to_numpy())
            if smoke:
                print(seed,stage,w,"verified four boundary routes and partial substitutions",flush=True)
                return
            planner.prior.pi.publish(dest/f"{stage}_{w}.npz",day=case.day,member=case.member,masks=ids)
            for exact in (0,1):
                for bits,masks in enumerate(ids[exact]):
                    delta=cell.delta[np.arange(n),np.searchsorted(stable.MASKS,masks)].mean(0)
                    for j,end in enumerate(stable.CONDITIONS):
                        d=delta[j]
                        pct=-100*d[0]/cell.air_base[j]
                        safe=(d[1:]<=stable.LIMIT[1:]+1e-9).all()
                        metrics.append(dict(seed=seed,stage=stage,world=w,anchor=("true" if exact else "estimate"),bits=bits,
                                            endpoint=end,saving_pct=pct,safe=safe,half=safe and pct>=.5-1e-9,**dict(zip(direct.MEASURES,d))))
        print(seed,stage,"complete",flush=True)
    pd.DataFrame(metrics).to_csv(dest/"metrics.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.smoke)
    else:
        d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/"metrics.csv") for s in range(10,15)])
        d.to_csv(HERE/"metrics.csv",index=False)
        d.query("endpoint in ['day','carry']").groupby(["seed","anchor","bits","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
