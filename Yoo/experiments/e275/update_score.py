"""Compare Gaussian, clipped, and same-state sign-averaged actor gradients on identical outcomes."""
import argparse
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import log_ndtr
from scipy.stats import norm

from shadow import HistoricalStudy, PAIRS, SIGMA, WORLDS, publish
from score_samples import features_from, returns
from head import save_complete
from update import apply, best_step, gradients

METHODS = ("reference","capg","clip_reflect","shield_reflect")


def clipped_scores(mu, noise, proposal):
    result = noise.copy()
    for sign in (-1,1):
        mask = proposal == sign
        # Orient both tails as an upper tail beyond z.
        z = (1-sign*mu[mask].astype(float))/SIGMA
        ratio = np.exp(-.5*z*z - .5*np.log(2*np.pi) - log_ndtr(-z))
        result[mask] = sign*ratio
    return result


def toy():
    for mu in (-1.03,-.98,.98,1.03):
        for sign in (-1.,1.):
            z = (1-sign*mu)/SIGMA
            if z > 10:  # Check the tail with nonnegligible probability by numerical integration.
                continue
            raw = np.array([sign*(z+1)])
            clipped = np.clip(mu+SIGMA*raw,-1,1)
            estimated = clipped_scores(np.array([mu]),raw,clipped).item()
            direct = sign*quad(lambda x:x*norm.pdf(x),z,np.inf)[0]/norm.sf(z)
            np.testing.assert_allclose(estimated,direct,atol=1e-12)
    eps = np.array([-2.,-.2,.2,2.])
    applied = np.array([-1.,0.,0.,1.])
    cost = 4+applied
    removed = np.where(applied==applied[::-1],0,eps)
    np.testing.assert_allclose((cost*eps).mean(),(cost*removed).mean())
    assert np.var(cost*removed) < np.var(cost*eps)


def estimate_pair(study,src,shadow,world,i,center,basis,base):
    filename=f"{world}_pair{i}.npz"
    with np.load(src/filename) as f:
        eps,command,airflow = f["noise"],f["proposal"],f["air"]
        adv = returns(f["costs"])-base
        phi = features_from(study,f["observations"],center,basis)
        original = f["gradient"].mean(axis=0)
    with np.load(shadow/filename) as f:
        assert f["source_sha256"].item()==sha256((src/filename).read_bytes()).hexdigest()
        mu=f["mean"]
        clip=command==f["opposite_proposal"]
        shield=airflow==f["opposite_air"]
        np.testing.assert_array_equal(clip,f["clip_same"])
        np.testing.assert_array_equal(shield,f["shield_same"])
    assert (shield | ~clip).all()
    tails = clipped_scores(mu,eps,command)
    scores = (eps,tails,np.where(clip,0,eps),np.where(shield,0,eps))
    parts = []
    for method,score in zip(METHODS,scores):
        if method=="reference" or not np.array_equal(score,eps):
            g = np.einsum("nt,ntf,ntc->fc",score/SIGMA,phi,adv,optimize=True).T/len(eps)
        else:
            g = original
        if method=="reference":
            np.testing.assert_allclose(g,original,rtol=1e-8,atol=1e-6)
            g = original
        parts.append(g)
    counts = [eps.size,np.count_nonzero(np.abs(command)==1),clip.sum(),shield.sum()]
    return np.array(parts),counts


def estimate_world(study,src,shadow,world,center,basis):
    with np.load(src/f"{world}_baseline.npz") as f:
        base = np.tile(returns(f["costs"]),(2,1,1))
        air = f["costs"][:,:,0].sum(axis=1).mean()
    blocks,counts = [],[]
    for i in range(PAIRS):
        parts,summary = estimate_pair(study,src,shadow,world,i,center,basis,base)
        blocks.append(parts)
        counts.append(summary)
    return np.array(blocks),np.array(counts),air


def prepare(seed,source,out):
    folder=out/f"s{seed}"
    with (folder/".fit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fit_path=folder/"fit.npz"
        src=source/f"s{seed}"
        if not fit_path.exists():
            study=HistoricalStudy(seed,out)
            with np.load(src/"basis.npz") as f:
                center,basis=f["center"],f["basis"]
            fitted=[estimate_world(study,src,folder,w,center,basis) for w in WORLDS]
            slopes,counts,air=map(np.array,zip(*fitted))
            publish(fit_path,slopes=slopes,counts=counts,air=air)
        with np.load(fit_path) as f:
            slopes,counts,air = f["slopes"],f["counts"],f["air"]
        assert slopes.shape==(2,4,4,3,65) and counts.shape==(2,4,4)
        records,guesses,estimates=[],{},{}
        for m,name in enumerate(METHODS):
            block = slopes[:,:,m]
            mean = block.mean(axis=1)
            gains=-100*mean[:,0]/air[:,None]
            water=mean[:,1:].reshape(4,-1)
            if name=="reference":
                for current,orig in zip((gains,water),gradients(src)):
                    np.testing.assert_array_equal(current,orig)
            else:
                guesses[name]=best_step(gains,water)
                estimates[name]=gains,water
            scat=np.sum((block-mean[:,None])**2,axis=(1,3))
            for j,w in enumerate(WORLDS):
                n,tail,clip,shield=counts[j].sum(axis=0)
                records.append(dict(seed=seed,method=name,world=w,steps=n,clipped=tail,clip_same=clip,
                                    shield_same=shield,extra_same=shield-clip,
                                    air_scatter=scat[j,0],nh_scatter=scat[j,1],do_scatter=scat[j,2]))
        save_complete(pd.DataFrame(records),folder/"diagnostics.csv")
        return guesses,estimates


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("toy","fit","learn","evaluate"))
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    a=p.parse_args()
    toy()
    if a.stage!="toy":
        directions,estimates=prepare(a.seed,a.source,a.out)
        if a.stage!="fit":
            apply(a.seed,a.out,a.stage,a.source,directions,estimates)
