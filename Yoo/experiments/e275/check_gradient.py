"""Compare all four estimators with derivatives of local Gaussian likelihoods at the frozen head."""
import argparse
from pathlib import Path

import numpy as np
import torch

from shadow import HistoricalStudy, SIGMA
from update_score import METHODS, estimate_pair


def audit(source,out,seed,world,pair):
    src,shadow=source/f"s{seed}",out/f"s{seed}"
    study=HistoricalStudy(seed,out)
    with np.load(src/"basis.npz") as f:
        center,basis=f["center"],f["basis"]
    with np.load(src/f"{world}_baseline.npz") as f:
        base=np.tile(f["costs"],(2,1,1))
    filename=f"{world}_pair{pair}.npz"
    with np.load(src/filename) as f:
        obs,noise,command,air,costs=(f[k] for k in ("observations","noise","proposal","air","costs"))
    with np.load(shadow/filename) as f:
        mu=torch.from_numpy(f["mean"].astype(float))
        clip_equal=torch.from_numpy(command==f["opposite_proposal"])
        shield_equal=torch.from_numpy(air==f["opposite_air"])
    baseline_returns=np.cumsum(base[:,::-1],axis=1)[:,::-1]
    expected,_=estimate_pair(study,src,shadow,world,pair,center,basis,baseline_returns)
    # Differentiate with respect to the actual 65 output coordinates, at their frozen value.
    hidden=study.head.hidden(obs.reshape(-1,obs.shape[-1]))
    features=np.column_stack([np.ones(len(hidden)),(hidden-center) @ basis.T])
    phi=torch.from_numpy(features.reshape(*obs.shape[:2],-1))
    theta=torch.zeros(phi.shape[-1],dtype=torch.float64,requires_grad=True)
    new_mean=mu+phi @ theta
    sampled=mu+SIGMA*torch.from_numpy(noise)
    opposite=mu-SIGMA*torch.from_numpy(noise)
    normal=torch.distributions.Normal(new_mean,SIGMA)
    log_density=normal.log_prob(sampled)
    c=torch.from_numpy(command)
    log_clipped=torch.where(c<=-1,torch.special.log_ndtr((-1-new_mean)/SIGMA),
                        torch.where(c>=1,torch.special.log_ndtr((new_mean-1)/SIGMA),log_density))
    # For a collapsed sign pair, log of the sum over the fixed two symmetric proposals
    # has at the original mean the conditional score of that sign orbit.
    log_pool=torch.logaddexp(log_density,normal.log_prob(opposite))
    log_terms=(log_density,log_clipped,torch.where(clip_equal,log_pool,log_density),
               torch.where(shield_equal,log_pool,log_density))
    suffix=np.cumsum((costs-base)[:,::-1],axis=1)[:,::-1].copy()
    returns=torch.from_numpy(suffix)
    for m,term in enumerate(log_terms):
        for k in range(3):
            objective=(term*returns[:,:,k]).sum()/len(obs)
            deriv,=torch.autograd.grad(objective,theta,retain_graph=True)
            np.testing.assert_allclose(deriv.numpy(),expected[m,k],atol=1e-6,rtol=1e-8)
        print(METHODS[m],world,seed,pair,"all 65 coordinates in three costs matched",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("pair",type=int,choices=range(4))
    a=p.parse_args()
    audit(a.source,a.out,a.seed,a.world,a.pair)
