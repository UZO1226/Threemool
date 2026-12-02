"""Fit at most three action leaves under separate endpoint and plant constraints."""
from dataclasses import dataclass
from itertools import product
import numpy as np

LIMIT = np.array([0.,0.,.05])
ACTIONS = [np.array(list(product(range(3),repeat=k))) for k in (1,2,3)]


@dataclass(frozen=True)
class Tree:
    actions: tuple
    root: tuple = ()
    child: tuple = ()
    side: int = 0

    def predict(self,x):
        leaves = np.zeros(len(x),int)
        if self.root:
            j,v = self.root
            right = x[:,j]>v
            leaves = right.astype(int)
            if self.child:
                j,v = self.child
                leaves = np.where(right==self.side,1+(x[:,j]>v).astype(int),0)
        return np.array(self.actions)[leaves]


def partitions(x):
    yield (),(),0,[np.ones(len(x),bool)]
    tests = []
    for j,col in enumerate(x.T):
        for value in np.unique(np.quantile(col,[.25,.5,.75])):
            right = col>value
            if right.any() and not right.all():
                tests.append(((j,float(value)),right))
    for root,right in tests:
        yield root,(),0,[~right,right]
    for root,right in tests:
        for child,high in tests:
            for side in (0,1):
                branch = right==side
                leaves = [~branch,branch & ~high,branch & high]
                if all(q.any() for q in leaves):
                    yield root,child,side,leaves


def fit(x,cost):
    # cost axes are observation, action, scenario, endpoint measure.
    best,rule = -np.inf,Tree((0,))
    for root,child,side,leaves in partitions(x):
        choices = ACTIONS[len(leaves)-1]
        summed = sum(cost[mask].sum(0)[choices[:,k]] for k,mask in enumerate(leaves))
        legal = (summed[...,1:]<=LIMIT+1e-10).all(axis=(1,2))
        scores = np.where(legal,-summed[...,0].max(1),-np.inf)
        i = int(scores.argmax())
        if scores[i]>best+1e-10:
            best = float(scores[i])
            rule = Tree(tuple(map(int,choices[i])),root,child,side)
    if np.isfinite(best):
        value = cost[np.arange(len(x)),rule.predict(x)].sum(0)
        np.testing.assert_allclose(-value[:,0].max(),best,atol=1e-8,rtol=0)
        assert (value[:,1:]<=LIMIT+1e-8).all()
    return rule,best


def test():
    rng=np.random.default_rng(408)
    x = rng.integers(0,4,(9,3))
    c = rng.normal(size=(9,3,4,4))
    c[:,0,:,1:] = 0
    _,value = fit(x,c)
    direct = -np.inf
    for a,b,side,leaves in partitions(x):
        for picks in ACTIONS[len(leaves)-1]:
            rule = Tree(tuple(picks),a,b,side)
            actual = c[np.arange(len(x)),rule.predict(x)].sum(0)
            if (actual[:,1:]<=LIMIT+1e-10).all():
                direct=max(direct,-actual[:,0].max())
    np.testing.assert_allclose(value,direct,rtol=0,atol=1e-9)
