"""Reconstruct one fold from training observations and independently evaluate its held score."""
import argparse
from pathlib import Path

import numpy as np

from baseline import HistoricalStudy, METHODS, PAIRS, SIGMA, returns


def audit(source, out, seed, world, held):
    sample = source/f"s{seed}"
    study = HistoricalStudy(seed,out)
    with np.load(sample/"basis.npz") as f:
        center,basis = f["center"],f["basis"]
    with np.load(sample/f"{world}_baseline.npz") as f:
        zero = returns(f["costs"])
    with np.load(out/f"s{seed}/fit.npz") as f:
        j = ("raw","refit").index(world)
        coefs,slopes,errors = (f[k][j,:,held] for k in ("fits","slopes","mse"))
    balance = np.zeros_like(coefs)
    mass = np.zeros(len(METHODS))
    estimate = np.zeros_like(slopes)
    held_error = np.zeros_like(errors)
    for pair in range(PAIRS):
        with np.load(sample/f"{world}_pair{pair}.npz") as f:
            obs, noise, costs = f["observations"], f["noise"], f["costs"]
        for ep,trajectory in enumerate(obs):
            x = np.clip(study.agent.obs_normalizer(trajectory),-10,10).astype(float)
            time = np.arange(len(x))/100
            design = np.column_stack([x,x**2,time,time**2,time**3,np.ones(len(x))])
            hidden = study.head.hidden(trajectory)
            phi = np.column_stack([np.ones(len(x)),(hidden-center) @ basis.T])
            score = phi * (noise[ep]/SIGMA)[:,None]
            target = np.cumsum(costs[ep,::-1],axis=0)[::-1]-zero[ep%len(zero)]
            for m,name in enumerate(METHODS):
                residual = target-design @ coefs[m]
                if pair == held:
                    estimate[m] += residual.T @ score/len(obs)
                    held_error[m] += (residual**2).mean(axis=0)/len(obs)
                elif name != "reference":
                    w = np.square(score).sum(axis=1) if name == "weighted" else np.ones(len(x))
                    mass[m] += w.sum()
                    balance[m] += design.T @ (w[:,None]*residual)
    for m in (1,2):
        np.testing.assert_allclose(balance[m]/mass[m],1e-5*coefs[m],atol=5e-5,rtol=1e-4)
    # Per-episode and whole-batch torch matrix products can differ slightly in float32.
    np.testing.assert_allclose(estimate,slopes,atol=.12,rtol=2e-5)
    np.testing.assert_allclose(held_error,errors,atol=1e-6,rtol=1e-8)
    print(seed,world,held,"fit normal equations, held gradients and held errors reconstructed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("held",type=int,choices=range(PAIRS))
    a=p.parse_args()
    audit(a.source,a.out,a.seed,a.world,a.held)
