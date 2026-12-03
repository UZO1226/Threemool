"""Recompute optimality bounds and witness endpoint constraints from raw path integrals."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from release_bound import HERE,PROJECT,NAMES,WORLDS,LIMIT,SCALE,ENDS
from verify_training import endpoints


def verify(root):
    keys = ["seed","stage","scope","benchmark"]
    bounds = pd.read_csv(HERE/"bounds.csv").set_index(keys)
    dual = pd.read_csv(HERE/"dual.csv").groupby(keys)
    weights = pd.read_csv(HERE/"weights.csv").groupby(keys)
    proofs = pd.read_csv(HERE/"witness.csv").groupby(keys)
    assert set(bounds.index)==set(weights.groups)==set(dual.groups)
    assert set(bounds.index[bounds.integer])==set(proofs.groups)
    for (seed,stage),group in bounds.groupby(level=["seed","stage"]):
        raw = {}
        for world in WORLDS:
            suf = Path(f"s{seed}")/f"{stage}_{world}.npz"
            with np.load(root/"e690_earlier_supply_pairs"/suf) as old,np.load(root/"e691_joint_supply_policy"/suf) as orig,np.load(root/PROJECT/suf) as f:
                day,member = f["day"],f["member"]
                neutral = endpoints(old["off"])
                pathcost = np.stack([endpoints(orig["joint"] if k=="original" else f[k]) for k in NAMES],axis=1)
                raw[world] = pathcost-neutral[:,None]
                raw[world][...,0] *= 100/neutral[...,0].mean(axis=0)
        for key,bnd in group.iterrows():
            _,_,scope,test = key
            worlds = WORLDS if scope in ("paired","date") else (scope,)
            costs = np.concatenate([raw[w].reshape(len(day),4,8) for w in worlds],axis=-1)/len(day)
            if scope=="date":
                costs = np.stack([costs[day==d].sum(axis=0) for d in sorted(set(day))])
            scale,limit = (np.tile(v,2*len(worlds)) for v in (SCALE,LIMIT))
            if test=="air":
                costs[...,np.arange(len(scale))%4!=0] = 0.
            slots = weights.get_group(key)
            mix = np.zeros(costs.shape[:2])
            mix[slots.unit,slots.arm] = slots.weight
            assert (mix>=0).all()
            np.testing.assert_allclose(mix.sum(axis=1),1,atol=1e-9,rtol=0)
            d = dual.get_group(key).set_index(["world","end","field"])
            basis = [(w,e,f) for w in worlds for e in ENDS for f in ("air_pct","nh","do","mean_nh")]
            q = d.loc[basis,"weight"].to_numpy()
            assert q.min()>=-1e-9 and abs(q.sum()-1)<1e-8
            upper = ((np.einsum("ua,uak->k",mix,costs)-limit)/scale).max()
            lower = np.einsum("uak,k->ua",costs,q/scale).min(axis=1).sum()-np.dot(limit,q/scale)
            np.testing.assert_allclose([upper,lower],[bnd.upper,bnd.lower],atol=1e-8,rtol=0)
            assert bnd.fractional==(upper<=1e-8) and (bnd.fractional or lower>1e-8)
            if not bnd.integer:
                continue
            proof = proofs.get_group(key)
            arms = []
            for w in worlds:
                picked = proof.query("world==@w").set_index(["day","member"]).loc[list(zip(day,member))].arm.to_numpy()
                check = raw[w][np.arange(len(day)),picked].mean(axis=0)
                assert (check[:,0]<=LIMIT[0]+1e-8).all()
                if test=="all":
                    assert (check<=LIMIT+1e-8).all()
                if scope=="date":
                    assert all(len(np.unique(picked[day==d]))==1 for d in set(day))
                arms.append(picked)
            if len(arms)==2:
                np.testing.assert_array_equal(*arms)
    print(len(bounds),"certified problems and",len(proofs.groups),"integer allocations verified")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
