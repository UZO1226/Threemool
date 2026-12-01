"""Fit a full FCSRL head from paired deterministic continuations with three credit horizons."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import norm

from branches import BINS, HistoricalStudy, SIGMA, WORLDS, branch_draws, publish
from score_samples import features_from
from head import save_complete
from update import apply, best_step

HORIZONS = {"immediate":1,"hour":4,"remaining":95}
NORMALIZER = SIGMA*np.sqrt(2*np.pi)


def toy():
    mu,threshold=.3,.34
    cutoff=abs(threshold-mu)/SIGMA
    for fn,expected in ((lambda x:x,1.),(lambda x:x*x,2*mu),
                        (lambda x:float(x>threshold),norm.pdf((threshold-mu)/SIGMA)/SIGMA)):
        def integrand(radius):
            return (fn(mu+SIGMA*radius)-fn(mu-SIGMA*radius))*radius*np.exp(-radius**2/2)/NORMALIZER
        actual=quad(integrand,0,cutoff)[0]+quad(integrand,cutoff,np.inf)[0]
        np.testing.assert_allclose(actual,expected,atol=1e-9)
    v=np.arange(95)**2
    assert sum((b-a)*v[a:b].mean() for a,b in BINS)==v.sum()


def paired_costs(flow,states,start,h):
    mask=(np.arange(flow.shape[-1])[None,:]>=start[:,None]) & (
          np.arange(flow.shape[-1])[None,:]<start[:,None]+h)
    costs=np.stack((.25*flow,15*(states[:,:,:,0]>4),15*(states[:,:,:,2:].max(axis=-1)>2)),axis=-1)
    return ((costs[0]-costs[1])*mask[:,:,None]).sum(axis=1)


def fold(study,src,folder,seed,world,center,basis):
    with np.load(src/f"{world}_baseline.npz") as f:
        air=f["costs"][:,:,0].sum(axis=1).mean()
        obs,day,member=f["observations"],f["day"],f["member"]
    times,radii=branch_draws(seed,len(day))
    rows,parts=[],[]
    ids=np.arange(len(day))
    for i,(lo,hi) in enumerate(BINS):
        with np.load(folder/f"{world}_stratum{i}.npz") as f:
            for k,v in (("time",times[i]),("radius",radii[i]),("day",day),("member",member),("signs",[1,-1])):
                np.testing.assert_array_equal(f[k],v)
            start=f["time"]
            assert np.all((lo<=start)&(start<hi))
            np.testing.assert_array_equal(obs[ids,start],f["branch_observation"])
            phi=features_from(study,f["branch_observation"][:,None,:],center,basis)[:,0]
            flows,states=f["supplied"],f["next_state"]
        same=flows[0,ids,start]==flows[1,ids,start]
        slopes=[]
        for method,h in HORIZONS.items():
            effect=paired_costs(flows,states,start,h)
            assert not effect[same].any()
            slopes.append((hi-lo)*(effect.T @ phi)/(len(day)*NORMALIZER))
            rows.append(dict(seed=seed,world=world,stratum=i,method=method,branches=len(day),
                             same_flow=same.sum(),different_air=np.count_nonzero(effect[:,0]),
                             different_nh=np.count_nonzero(effect[:,1]),different_do=np.count_nonzero(effect[:,2])))
        parts.append(slopes)
    return parts,rows,air


def prepare(seed,source,out):
    folder=out/f"s{seed}"
    src=source/f"s{seed}"
    study=HistoricalStudy(seed,out)
    with np.load(src/"basis.npz") as f:
        center,basis=f["center"],f["basis"]
    slopes,rows,air=[],[],[]
    for w in WORLDS:
        s,d,b=fold(study,src,folder,seed,w,center,basis)
        slopes.append(s)
        rows.extend(d)
        air.append(b)
    slopes=np.asarray(slopes)
    assert slopes.shape==(2,4,3,3,65)
    save_complete(pd.DataFrame(rows),folder/"diagnostics.csv")
    publish(folder/"fit.npz",slopes=slopes,air=air,methods=list(HORIZONS))
    directions,estimates={},{}
    for j,method in enumerate(HORIZONS):
        mean=slopes[:,:,j].sum(axis=1)
        gains=-100*mean[:,0]/np.asarray(air)[:,None]
        water=mean[:,1:].reshape(4,-1)
        directions[method]=best_step(gains,water)
        estimates[method]=(gains,water)
    return directions,estimates


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("toy","fit","learn","evaluate"))
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    a=p.parse_args()
    toy()
    if a.stage!="toy":
        folder=a.out/f"s{a.seed}"
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/".paired_stage.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            finished={"learn":"selection.csv","evaluate":"metrics.csv"}.get(a.stage)
            if finished and (folder/finished).is_file():
                raise SystemExit(0)
            dirs,slopes=prepare(a.seed,a.source,a.out)
            if a.stage!="fit":
                apply(a.seed,a.out,a.stage,a.source,dirs,slopes,record_nh4=True,retain_check_nh4=("remaining",))
