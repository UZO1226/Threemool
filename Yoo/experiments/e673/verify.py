"""Reintegrate saved physical paths and check all weekly primal and dual bounds."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from week_mix import HERE,policy,FIELDS,ENDS
from all_prefixes import PROJECT,sources,reached
from check_history import physical


def verify(root):
    ref = pd.read_csv(HERE.parent/"e672/decisions.csv").query("mode=='initial'").groupby(policy.KEY)
    archive = np.load(HERE.parent/"e672/iterations.npz")
    records = pd.read_csv(HERE/"bounds.csv",dtype={"seeds":str})
    weights = pd.read_csv(HERE/"weights.csv",dtype={"seeds":str}).groupby(["scope","seeds"])
    certs = pd.read_csv(HERE/"certificates.csv",dtype={"seeds":str}).groupby(["scope","seeds"])
    inputs = reached.logs()
    weeks = sorted(set(ref.obj.cutoff))
    all_rows = 0
    costs = {}
    base = {}
    rank = {}
    for key in inputs[0].groups:
        day,member,_,_,off,release,_ = sources(root,key,inputs)
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as f:
            paths = np.stack([release,f["traces"]],axis=1).reshape(12,*off.shape)
        n = len(day)
        ids = pd.MultiIndex.from_arrays([day,member],names=policy.ID)
        g = ref.get_group(key).set_index(policy.ID).loc[ids]
        delta = np.stack([physical(paths,end)-physical(off,end)[None] for end in ENDS],axis=2).swapaxes(0,1)
        for j,end in enumerate(ENDS):
            delta[:,:,j,0] *= 100/physical(off,end)[:,0].mean()
        z = np.zeros((len(weeks),24,2,4))
        menu = np.zeros((n,24),int)
        for i,w in enumerate(weeks):
            pos = np.flatnonzero(g.cutoff.to_numpy()==w)
            if not len(pos):
                continue
            if w+"_rows" in archive:
                ix = pd.Index(archive[w+"_rows"]).get_indexer(pos+all_rows)
                assert (ix>=0).all()
                menu[pos,:12] = archive[w+"_group_arms"][:,ix].T
                menu[pos,12:] = archive[w+"_pool_arms"][:,ix].T
            z[i] = delta[pos[:,None],menu[pos]].sum(axis=0)/n
        np.testing.assert_array_equal(menu[:,0],g.arm)
        costs[key],base[key],rank[key] = z,delta,(menu,ids)
        all_rows += n
    archive.close()
    for rec in records.itertuples():
        group = (rec.scope,rec.seeds)
        p = np.zeros((len(weeks),24))
        g = weights.get_group(group)
        p[[weeks.index(w) for w in g.cutoff],g.round_id] = g.weight
        np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-8)
        q = certs.get_group(group)
        assert min(p.min(),q.dual.min())>=-1e-8
        np.testing.assert_allclose(q.dual.sum(),1,atol=1e-8)
        loss = np.zeros_like(p)
        worst = -np.inf
        for key,rows in q.groupby(policy.KEY):
            assert str(key[0]) in rec.seeds.split("|") and rec.scope in (key[1],"both")
            aligned = rows.set_index(["end","field"]).loc[pd.MultiIndex.from_product([ENDS,FIELDS])]
            actual = (costs[key]*p[:,:,None,None]).sum(axis=(0,1))
            np.testing.assert_allclose(actual.flatten(),aligned.value,atol=1e-7,rtol=0)
            worst = max(worst,((actual-policy.LIMIT)/policy.SCALE).max())
            loss += (costs[key]*(aligned.dual.to_numpy().reshape(2,4)/policy.SCALE)).sum(axis=(-1,-2))
        shift = sum(row.dual*policy.LIMIT[FIELDS.index(row.field)]/policy.SCALE[FIELDS.index(row.field)]
                    for row in q.itertuples())
        lower = loss.min(axis=1).sum()-shift
        np.testing.assert_allclose([worst,lower],[rec.hi,rec.lo],atol=1e-7,rtol=0)
        assert (worst<=1e-8) if rec.feasible else (lower>1e-8)
    if (HERE/"path_witness.csv").stat().st_size>1:
        pathlog = pd.read_csv(HERE/"path_witness.csv").groupby(policy.KEY)
        count = 0
        for key,g in pathlog:
            menu,ids = rank[key]
            group = g.set_index(policy.ID).loc[ids]
            r = np.arange(len(menu))
            np.testing.assert_array_equal(menu[r,group.round_id],group.arm)
            other = "raw" if key[2]=="refit" else "refit"
            match = pathlog.get_group((key[0],key[1],other)).set_index(policy.ID).loc[ids]
            np.testing.assert_array_equal(match.round_id,group.round_id)
            assert (base[key][r,group.arm].mean(axis=0)<=policy.LIMIT+1e-8).all()
            count += len(menu)
        print(f"Verified {count} path choices.")
    print(f"Verified {len(records)} weekly optima and {len(certs.obj)} physical constraint values.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
