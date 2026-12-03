"""Fit the policy against physical constraints in chronological training groups."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp,softmax

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("period_constraint_actor",HERE.parent/"e463"/"policy.py")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)
PROJECT = "e465_date_group_policy"
METHODS = ("period","alternating","chronological")


def grouped_cost(flat,z,cost,group):
    w = flat.reshape(z.shape[-1],cost.shape[2])
    prob = softmax(z@w,axis=-1)
    mean = np.einsum("wnk,wnkj->wnj",prob,cost)
    aggregate = np.stack([mean[:,group==i].mean(axis=1) for i in range(2)],axis=1)
    value = base.TAU*logsumexp(aggregate/base.TAU)
    dual = softmax(aggregate/base.TAU,axis=None)
    row_weight = dual[:,group,:]/np.bincount(group)[group,None]
    preference = ((cost-mean[:,:,None,:])*row_weight[:,:,None,:]).sum(axis=-1)
    grad = np.einsum("wni,wnk->ik",z,prob*preference)
    return value+base.PENALTY*(w*w).sum(),(grad+2*base.PENALTY*w).ravel()


def partition(days,active):
    unique,index = np.unique(days,return_inverse=True)
    split = len(unique)//2
    chronological = (index>=split).astype(int)
    alternating = 1-(index%2)
    assert np.array_equal(np.bincount(chronological),np.bincount(alternating))
    groups = {"chronological":chronological,"alternating":alternating}
    eligible = all(active[g==i].any() for g in groups.values() for i in (0,1))
    return groups,eligible


class GroupPolicy(base.Policy):
    def training_problem(self,z,cost,banks,keep,method):
        days = banks[0].history.day[keep[0]]
        active = banks[0].history.active[keep[0]]
        np.testing.assert_array_equal(active,banks[1].history.active[keep[1]])
        if method=="period":
            return base.objective,(z,cost,"period")
        groups,eligible = partition(days,active)
        if not eligible:
            return base.objective,(z,cost,"period")
        group = groups[method]
        normalized = cost.copy().reshape(*cost.shape[:-1],2,4)
        for wi,(bank,k) in enumerate(zip(banks,keep)):
            hist = bank.history
            entire = hist.neutral[k,:,0].mean(axis=0)
            for i in (0,1):
                mask = group==i
                rows = k[mask]
                ref = hist.neutral[rows,:,0].mean(axis=0)
                air = normalized[wi,mask,:,:,0]
                normalized[wi,mask,:,:,0] = 1+(air-1)*entire/ref
                physical = hist.delta[rows].mean(axis=0)
                physical[...,0] *= 100/ref
                np.testing.assert_allclose(normalized[wi,mask].mean(axis=0),(physical-base.stable.LIMIT)/base.stable.UNIT,
                                           rtol=0,atol=1e-8)
        return grouped_cost,(z,normalized.reshape(cost.shape),group)


def checks():
    rng = np.random.default_rng(465)
    z = rng.normal(size=(2,7,3))
    cost = rng.normal(size=(2,7,4,8))
    group = np.array([0,0,0,1,1,1,1])
    w = rng.normal(size=12)
    v = rng.normal(size=12)
    eps = 1e-6
    val,grad = grouped_cost(w,z,cost,group)
    fd = (grouped_cost(w+eps*v,z,cost,group)[0]-grouped_cost(w-eps*v,z,cost,group)[0])/(2*eps)
    np.testing.assert_allclose(fd,grad@v,atol=1e-7,rtol=1e-6)
    # A relabeling of the two time groups leaves values and gradients invariant.
    swapped,derivative = grouped_cost(w,z,cost,1-group)
    np.testing.assert_allclose(val,swapped,rtol=0,atol=1e-12)
    np.testing.assert_allclose(grad,derivative,rtol=0,atol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        base.report(a.root,PROJECT,HERE,METHODS)
    else:
        checks()
        actor = GroupPolicy(a.smoke)
        base.shrink.run(a.root,a.seed,a.smoke,build=base.build,project_name=PROJECT,methods=METHODS,
                        audit_baseline=True,live=actor.live)
