"""Check legal branches, exact row scores and successful allocations from stored flow traces."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from target_audit import HERE, Controller, prior
from all_prefixes import sources, reached, PROJECT
from check_history import physical, sensor


def verify(root):
    choices = pd.read_csv(HERE/"choices.csv")
    prices = pd.read_csv(HERE/"prices.csv").set_index(["context","cutoff","seed","world","end"])
    bounds = pd.read_csv(HERE/"bounds.csv")
    proofs = pd.read_csv(HERE/"witness.csv")
    keys = ["seed","stage","menu","kind","scope"]
    assert set(proofs.groupby(keys).groups)==set(bounds.loc[bounds.integer,keys].itertuples(index=False,name=None))
    common = proofs.query("scope=='paired'").pivot(index=keys+["day","member"],columns="world",values="option")
    np.testing.assert_array_equal(common.raw,common.refit)
    with np.load(root/"e683_retrained_controllers/controllers.npz") as archive:
        models = {k[:-7]:Controller.restore(archive,k[:-7]) for k in archive if k.endswith("_center")}
    inputs = reached.logs()
    verified = 0
    for cell,group in choices.groupby(["seed","stage","world"]):
        seed,stage,world = cell
        days,members,code,_,off,release,_ = sources(root,cell,inputs)
        with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as archive:
            paths = np.stack([release,archive["traces"]],axis=1).reshape(12,*off.shape)
        ids = pd.MultiIndex.from_arrays([days,members],names=["day","member"])
        ends = prior.nearby.ENDS
        actual = np.stack([physical(paths,end) for end in ends],axis=2)
        base = np.stack([physical(off,end) for end in ends],axis=1)
        delta = actual-base
        proof = proofs.query("seed==@seed and stage==@stage and world==@world")
        for menu,g in group.groupby("mode"):
            g = g.set_index(["day","member"]).loc[ids]
            allowed = np.ones((len(ids),12),bool)
            scores = np.zeros_like(allowed,dtype=float)
            for i,row in enumerate(g.itertuples()):
                if row.step<0:
                    allowed[i,1:] = False
                    continue
                price = prices.loc[[(row.training_context,row.cutoff,seed,world,end) for end in ends]]
                assert (price.step==row.step).all()
                weights = price[prior.nearby.FIELDS].to_numpy()/prior.nearby.policy.SCALE
                weights[:,0] *= 100/price.neutral_air
                scores[i] = (delta[:,i]*weights).sum(axis=(1,2))
                if menu=="first_last" and code[i]:
                    t = 15+6*((code[i]-1)//3)
                    model = models[f"{row.training_context}_{row.cutoff}"]
                    for p in range(3):
                        path = paths[4*p,i]
                        observed = np.r_[sensor(path,t),sensor(path,t+1)]
                        wrong = 4*p+2*(1-model.choose(1+p,observed)[0])
                        allowed[i,wrong:wrong+2] = False
                if not code[i]:
                    np.testing.assert_allclose(delta[:,i],np.broadcast_to(delta[0,i],delta[:,i].shape))
            rr = np.arange(len(g))
            minimum = np.where(allowed,scores,np.inf).min(axis=1)
            tolerance = 1e-12*np.maximum(1,np.where(allowed,np.abs(scores),0).max(axis=1))
            def check(arm,is_minimum):
                assert allowed[rr,arm].all()
                if is_minimum:
                    assert (scores[rr,arm]<=minimum+tolerance+2e-12).all()
            check(g.arm.to_numpy(),True)
            for (kind,scope),h in proof.query("menu==@menu").groupby(["kind","scope"]):
                arm = h.set_index(["day","member"]).loc[ids].arm.to_numpy()
                check(arm,kind=="minimum_ties")
                change = delta[arm,rr].mean(axis=0)
                change[:,0] *= 100/base[:,:,0].mean(axis=0)
                assert (change<=prior.nearby.policy.LIMIT+1e-8).all()
                verified += len(ends)
    print(f"{len(choices)} decisions, {len(proofs)} assignments, {verified} endpoints verified")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
