"""Choose an executable flow sequence by learning its observed two-horizon preference."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e452"))
import shrink

model, direct, stable, planner = shrink.model, shrink.direct, shrink.stable, shrink.planner
PROJECT = "e461_observed_flow_ranking"
METHODS = ("constant", "point", "rank")
PENALTY = .01


def preference(outcomes, neutral):
    scaled = outcomes-neutral[:,None]
    scaled[...,0] *= 100 / neutral[:,None,:,0]
    violation, air = direct.scores((scaled-stable.LIMIT)/stable.UNIT)
    smaller = violation[:,:,None] < violation[:,None,:]
    tie = violation[:,:,None] == violation[:,None,:]
    better = smaller | (tie & (air[:,:,None] < air[:,None,:]))
    assert not (better & better.swapaxes(1,2)).any()
    rank = better.sum(axis=1) / (better.shape[1]-1)
    assert (rank.min(axis=1)==0).all()
    return rank


@dataclass
class Bank(model.Bank):
    ranks: np.ndarray


def features(q):
    return np.concatenate((q[...,0,:7], q[..., :,7]), axis=-1)


def build(case):
    bank = model.build(case)
    data = direct.extract(case)
    rank = preference(data.outcomes[data.active],data.neutral[data.active])
    return Bank(bank.day,bank.features,bank.remainder,bank.air_base,rank)


def loss(w, x, ranks):
    w = w.reshape(x.shape[1],ranks.shape[1])
    score = x@w
    best = ranks==0
    pairs = best[:,:,None] & ~best[:,None,:]
    weights = pairs / np.maximum(1,pairs.sum(axis=(1,2)))[:,None,None]
    excess = np.maximum(0, 1+score[:,:,None]-score[:,None,:])
    weighted = weights*excess
    value = (weighted*excess).sum()/len(x) + PENALTY*(w*w).sum()
    deriv = 2*(weighted.sum(axis=2)-weighted.sum(axis=1))/len(x)
    grad = x.T@deriv + 2*PENALTY*w
    return value, grad.ravel()


class Ranking:
    def __init__(self):
        self.fits = {}

    def fit(self,banks,eligible,method):
        key = method, tuple((id(b),k.tobytes()) for b,k in zip(banks,eligible))
        if key not in self.fits:
            for b,k in zip(banks,eligible):
                _,counts = np.unique(b.day[k],return_counts=True)
                assert (counts==5).all()
            x = np.concatenate([features(b.features[k]) for b,k in zip(banks,eligible)])
            rank = np.concatenate([b.ranks[k] for b,k in zip(banks,eligible)])
            center,scale = x.mean(axis=0),x.std(axis=0)
            scale[scale<1e-8] = 1
            z = np.column_stack((np.ones(len(x)), (x-center)/scale))
            if method=="constant":
                z = z[:,:1]
            if method=="point":
                gram = z.T@z/len(z) + PENALTY*np.eye(z.shape[1])
                rhs = z.T@rank/len(z)
                coef = np.linalg.solve(gram,rhs)
                np.testing.assert_allclose(gram@coef,rhs,rtol=0,atol=1e-8)
            else:
                assert method in ("rank","constant")
                initial = np.zeros(z.shape[1]*rank.shape[1])
                result = minimize(loss,initial,jac=True,args=(z,rank),method="L-BFGS-B",
                                  options={"ftol":1e-12,"gtol":1e-7,"maxiter":350})
                if not result.success or np.abs(result.jac).max()>5e-5:
                    raise RuntimeError(f"ranking optimization failed: {result.message}, gradient {np.abs(result.jac).max()}")
                coef = result.x.reshape(z.shape[1],-1)
            self.fits[key] = center,scale,coef
        return self.fits[key]

    def select(self,banks,eligible,q,cost,method):
        if any(len(np.unique(b.day[k]))<2 for b,k in zip(banks,eligible)):
            mask,_ = shrink.effect.select(banks,eligible,q,cost,"anchored")
            return mask,None
        center,scale,coef = self.fit(banks,eligible,method)
        x = np.r_[1.,(features(q)-center)/scale][:len(coef)]
        return int(direct.IDS[np.argmin(x@coef)]), None


def smoke_check():
    rng = np.random.default_rng(461)
    x = rng.normal(size=(5,3))
    ranks = np.array([[0,.3,.6,1],[0,0,.5,1],[0,0,0,0],[1,.2,0,0],[0,.5,1,1]])
    weight = rng.normal(size=12)/4
    value,grad = loss(weight,x,ranks)
    plain = 0.
    for row,r in zip(x,ranks):
        s = row@weight.reshape(3,-1)
        pairs = [max(0.,1+s[i]-s[j])**2 for i in np.flatnonzero(r==0) for j in np.flatnonzero(r>0)]
        plain += (np.mean(pairs) if pairs else 0.) / len(x)
    np.testing.assert_allclose(value,plain+PENALTY*(weight**2).sum())
    direction = rng.normal(size=12)
    eps = 1e-6
    numeric = (loss(weight+eps*direction,x,ranks)[0]-loss(weight-eps*direction,x,ranks)[0])/(2*eps)
    np.testing.assert_allclose(numeric,grad@direction,rtol=1e-7,atol=1e-7)


def report(root):
    tables, choices = [], []
    for seed in range(10,15):
        dest = root/PROJECT/f"s{seed}"
        tables.append(pd.read_csv(dest/"metrics.csv"))
        oracle = pd.read_csv(root/"e453_anchor_contrast_information"/f"s{seed}"/"choices.csv")
        oracle = oracle.query("mode=='own'").set_index(["stage","world","day","member"]).sort_index()
        for stage in stable.STAGES:
            for w in stable.WORLDS:
                case = planner.prior.load(root,seed,stage,w)
                sample = direct.extract(case)
                rank = preference(sample.outcomes,sample.neutral)
                keys = [(stage,w,str(day),member) for day,member in zip(case.day,case.member)]
                np.testing.assert_array_equal(direct.IDS[np.argmin(rank,axis=1)], oracle.loc[keys,"mask"].to_numpy())
                active = sample.active
                for method in ("nearest",*METHODS):
                    f = dest/f"{stage}_{w}_{method}.npz"
                    if method=="nearest":
                        f = root/shrink.effect.PROJECT/f"s{seed}"/f"{stage}_{w}_anchored.npz"
                    with np.load(f) as saved:
                        for key in ("day","member"):
                            np.testing.assert_array_equal(saved[key],getattr(case,key))
                        ids = saved["mask"]
                        np.testing.assert_array_equal(saved["trace"],case.paths[ids,np.arange(len(active))])
                    selected = rank[np.arange(len(rank)),np.searchsorted(direct.IDS,ids)][active]
                    choices.append(dict(seed=seed,stage=stage,world=w,method=method,active=int(active.sum()),
                                        best=int((selected==0).sum()),mean_rank=selected.mean()))
    d = pd.concat(tables)
    d.to_csv(HERE/"metrics.csv",index=False)
    d.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    pd.DataFrame(choices).to_csv(HERE/"preferences.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        smoke_check()
        shrink.run(a.root,a.seed,a.smoke,build=build,selector=Ranking().select,project_name=PROJECT,
                   methods=METHODS,audit_baseline=True)
