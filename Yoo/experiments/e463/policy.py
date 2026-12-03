"""Fit a guarded schedule policy against period-level physical constraints."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e461"))
import rank

shrink, model, direct, stable, planner = rank.shrink, rank.model, rank.direct, rank.stable, rank.planner
PROJECT = "e463_period_constraint_policy"
METHODS = ("constant","path","period")
TAU, PENALTY = .25, .01


@dataclass
class History:
    day: np.ndarray
    active: np.ndarray
    feature: np.ndarray
    delta: np.ndarray
    neutral: np.ndarray
    index: np.ndarray


def build(case):
    bank = model.build(case)
    sample = direct.extract(case)
    x = np.zeros((len(case.day),9))
    x[sample.active] = rank.features(bank.features)
    index = np.cumsum(sample.active)-1
    bank.history = History(sample.days,sample.active,x,sample.outcomes-sample.neutral[:,None],sample.neutral,index)
    return bank


def objective(flat,z,cost,method):
    # Arrays contain process, trajectory, candidate, and eight horizon-specific limits.
    w = flat.reshape(z.shape[-1],cost.shape[2])
    probs = softmax(z@w,axis=-1)
    mean = np.einsum("wnk,wnkj->wnj",probs,cost)
    if method=="path":
        value = TAU*logsumexp(mean/TAU,axis=-1).mean()
        dual = softmax(mean/TAU,axis=-1)/np.prod(mean.shape[:2])
    else:
        aggregate = mean.mean(axis=1)
        value = TAU*logsumexp(aggregate/TAU)
        dual = softmax(aggregate/TAU,axis=None)[:,None,:]/mean.shape[1]
    weighted = ((cost-mean[:,:,None,:])*dual[:,:,None,:]).sum(axis=-1)
    grad = np.einsum("wni,wnk->ik",z,probs*weighted)
    return value+PENALTY*(w*w).sum(),(grad+2*PENALTY*w).ravel()


class Policy:
    def __init__(self,smoke):
        self.cache = {}
        self.smoke = smoke

    def training_problem(self,z,cost,banks,keep,method):
        return objective, (z,cost,method)

    def training_features(self,banks,keep,method):
        return [b.history.feature[k] for b,k in zip(banks,keep)]

    def projection(self,method):
        return None

    def current_features(self,banks,eligible,q,method,extra):
        return rank.features(q)

    def fit(self,banks,keep,method):
        key = method,tuple((id(b),k.tobytes()) for b,k in zip(banks,keep))
        if key not in self.cache:
            features = self.training_features(banks,keep,method)
            costs, active = [],[]
            for bank,k in zip(banks,keep):
                h = bank.history
                active.append(h.active[k])
                physical = h.delta[k].copy()
                air_base = h.neutral[k,:,0].mean(axis=0)
                physical[...,0] *= 100/air_base
                normalized = (physical-stable.LIMIT)/stable.UNIT
                base = h.neutral[k].mean(axis=0)
                raw = h.delta[k].mean(axis=0)
                raw[...,0] *= 100/base[:,0]
                np.testing.assert_allclose(normalized.mean(axis=0),(raw-stable.LIMIT)/stable.UNIT,rtol=0,atol=1e-8)
                costs.append(normalized.reshape(len(k),len(direct.IDS),-1))
            np.testing.assert_array_equal(banks[0].history.day[keep[0]],banks[1].history.day[keep[1]])
            x,active = np.stack(features),np.stack(active)
            center,scale = x[active].mean(axis=0),x[active].std(axis=0)
            scale[scale<1e-8] = 1
            z = np.concatenate((np.ones((*x.shape[:2],1)),(x-center)/scale),axis=-1)
            if method=="constant":
                z = z[...,:1]
            cost = np.stack(costs)
            initial = np.zeros(z.shape[-1]*len(direct.IDS))
            loss, arguments = self.training_problem(z,cost,banks,keep,method)
            fit = minimize(loss,initial,jac=True,args=arguments,method="L-BFGS-B",
                           options={"ftol":1e-12,"gtol":1e-7,"maxiter":300})
            if not fit.success or np.abs(fit.jac).max()>1e-4:
                raise RuntimeError(f"period fit {fit.message}, gradient {np.abs(fit.jac).max()}")
            self.cache[key] = center,scale,fit.x.reshape(z.shape[-1],-1)
        return self.cache[key]

    def live(self,study,case,stage,world,dyn,banks,method,selector):
        prob = np.zeros((len(case.day),len(direct.IDS)))
        prob[:,0] = 1
        active = np.flatnonzero(case.code)
        steps = 14+6*((case.code[active]-1)//3)
        visits = iter(active[np.argsort(steps,kind="stable")])
        def choose(histories,eligible,q,cost,kind,*extra):
            row = next(visits)
            assert int(q[0,6])==14+6*((case.code[row]-1)//3)
            np.testing.assert_array_equal(q[:,7],case.actions[0,row,:2])
            small = [h.index[k[h.active[k]]] for h,k in zip(histories,eligible)]
            if any(len(np.unique(b.day[k]))<2 for b,k in zip(banks,small)):
                ident,_ = shrink.effect.select(banks,small,q,cost,"anchored")
                prob[row] = direct.IDS==ident
            else:
                center,scale,coef = self.fit(banks,eligible,kind)
                features = self.current_features(banks,eligible,q,kind,extra)
                x = np.r_[1.,(features-center)/scale][:len(coef)]
                prob[row] = softmax(x@coef)
            return int(direct.IDS[prob[row].argmax()]),None
        result = model.live(study,case,stage,world,dyn,[b.history for b in banks],method,selector=choose,
                            release_projection=self.projection(method))
        assert next(visits,None) is None
        np.testing.assert_array_equal(result[0],direct.IDS[prob.argmax(axis=1)])
        np.testing.assert_allclose(prob.sum(axis=1),1,rtol=0,atol=1e-12)
        if not self.smoke:
            planner.prior.pi.publish(study.out/f"{stage}_{world}_{method}_probs.npz",day=case.day,member=case.member,
                                     masks=direct.IDS,prob=prob)
        return result


def test_gradients():
    g = np.random.default_rng(463)
    z,c,w = g.normal(size=(2,5,4)),g.normal(size=(2,5,3,8)),g.normal(size=12)/8
    v = g.normal(size=len(w))
    for method in ("path","period"):
        value,grad = objective(w,z,c,method)
        eps = 1e-6
        fd = (objective(w+eps*v,z,c,method)[0]-objective(w-eps*v,z,c,method)[0])/(2*eps)
        np.testing.assert_allclose(fd,grad@v,rtol=1e-6,atol=1e-7)
        assert np.isfinite(value)


def report(root,project=PROJECT,report_dir=HERE,methods=METHODS):
    physical,mixtures = [],[]
    for seed in range(10,15):
        dest = root/project/f"s{seed}"
        physical.append(pd.read_csv(dest/"metrics.csv"))
        for stage in stable.STAGES:
            for world in stable.WORLDS:
                cell = stable.load(root,seed,stage,world)
                for method in methods:
                    with np.load(dest/f"{stage}_{world}_{method}_probs.npz") as f:
                        np.testing.assert_array_equal(f["day"],cell.day)
                        np.testing.assert_array_equal(f["member"],cell.member)
                        np.testing.assert_array_equal(f["masks"],stable.MASKS)
                        prob = f["prob"]
                    delta = (prob[:,:,None,None]*cell.delta).sum(axis=1).mean(axis=0)
                    for j,end in enumerate(stable.CONDITIONS):
                        d = delta[j]
                        pct = -100*d[0]/cell.air_base[j]
                        safe = (d[1:]<=stable.LIMIT[1:]+1e-9).all()
                        mixtures.append(dict(seed=seed,stage=stage,world=world,method=method,endpoint=end,
                                             safe=safe,half=safe and pct>=.5-1e-9,saving_pct=pct,**dict(zip(direct.MEASURES,d))))
    for name,frame in (("metrics",pd.concat(physical)),("mixture",pd.DataFrame(mixtures))):
        frame.to_csv(report_dir/f"{name}.csv",index=False)
        f = "by_seed.csv" if name=="metrics" else "mixture_by_seed.csv"
        frame.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(report_dir/f)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        test_gradients()
        actor = Policy(a.smoke)
        shrink.run(a.root,a.seed,a.smoke,build=build,project_name=PROJECT,methods=METHODS,audit_baseline=True,live=actor.live)
