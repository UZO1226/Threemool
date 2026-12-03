"""A fitted three-decision controller. Scoring uses only the reached sensor history."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Controller:
    center: np.ndarray
    scale: np.ndarray
    offset: np.ndarray
    beta: np.ndarray

    @classmethod
    def default(cls):
        return cls(np.zeros((10,15)),np.ones((10,15)),np.zeros((10,2)),np.zeros((10,15,2)))

    def choose(self,node,observed):
        width = 5 if node==0 else 10 if node<4 else 15
        contrasts = 2 if node==0 else 1
        assert 0 <= node < 10 and observed.shape[-1]==width
        x = (np.atleast_2d(observed)-self.center[node,:width])/self.scale[node,:width]
        value = x @ self.beta[node,:width,:contrasts]+self.offset[node,:contrasts]
        return np.column_stack((np.zeros(len(x)),value)).argmin(axis=1)

    def follow(self,size,sensor):
        """sensor(rows, branch, width) returns only observations supplied up to this decision."""
        rows = np.arange(size)
        rank = self.choose(0,sensor(rows,0,5))
        branch = 2*rank
        for p in np.unique(rank):
            r = rows[rank==p]
            branch[r] += self.choose(1+p,sensor(r,2*p,10))
        arm = 2*branch
        for b in np.unique(branch):
            r = rows[branch==b]
            arm[r] += self.choose(4+b,sensor(r,b,15))
        return arm

    def arrays(self,prefix):
        return {f"{prefix}_{k}":v for k,v in vars(self).items()}

    @classmethod
    def restore(cls,archive,prefix):
        return cls(*(archive[f"{prefix}_{k}"] for k in ("center","scale","offset","beta")))


def fit_controller(bank,x,price):
    from recursive import fit_contrast, policy

    model = Controller.default()
    if price is None:
        return model
    active = np.flatnonzero(bank.frame.active)
    day = bank.frame.day.iloc[active]
    weight = 1/day.map(day.value_counts()).to_numpy()
    cost = np.empty(bank.delta.shape[:2])
    groups = sorted(bank.frame.groupby(["seed","world"]).indices.items())
    assert len(groups)==len(price)
    for (_,group),w in zip(groups,price):
        norm = bank.delta[group]/policy.SCALE
        norm[...,0] *= 100/bank.base[group,:,0].mean(axis=0)
        cost[group] = (norm*w).sum(axis=(-2,-1))/len(group)
    cost = cost[active]/weight[:,None]
    x = x[active]
    rr = np.arange(len(x))

    def fit(node,observed,values):
        width = observed.shape[-1]
        changes = values[:,1:]-values[:,:1]
        k = changes.shape[1]
        mu,sd,intercept,beta = fit_contrast(observed,changes,weight)
        model.center[node,:width],model.scale[node,:width] = mu,sd
        model.offset[node,:k],model.beta[node,:width,:k] = intercept,beta
        return model.choose(node,observed)

    final = np.empty((len(rr),6),int)
    for b in range(6):
        final[:,b] = 2*b + fit(4+b,x[:,b,:15],cost[:,2*b:2*b+2])
    later = np.empty((len(rr),3),int)
    for p in range(3):
        possible = final[:,2*p:2*p+2]
        next_bit = fit(1+p,x[:,2*p,:10],cost[rr[:,None],possible])
        later[:,p] = possible[rr,next_bit]
    fit(0,x[:,0,:5],cost[rr[:,None],later])
    return model
