"""Rebuild policy payoffs and all mixture certificates from physical path archives."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from common_mixture import HERE, cap, fb, policy, PARTITIONS, FIELDS
sys.path.insert(0, str(HERE.parent/"e661"))
from e661.audit import sense


def nearest(values, records):
    ordered = records.sort_values("state")
    centers = np.stack([np.fromstring(s, sep="|") for s in ordered.center])
    scale = np.fromstring(ordered.scale.iloc[0], sep="|")
    return np.sum(((values[:,None]-centers)/scale)**2, axis=2).argmin(axis=1)


def leaves(values, nodes):
    out = []
    for row in values:
        def side(node):
            field, threshold = node
            return int(field>=0 and row[field]>threshold)
        branch = side(nodes[0])
        out.append(2*branch+side(nodes[1+branch]))
    return np.array(out)


def rebuild(root):
    monday = cap.CUTOFF
    centers = pd.read_csv(HERE.parent/"e656/centers.csv").query("method=='expanded' and cutoff==@monday")
    trees = []
    for folder in ("e661", "e662/flow"):
        rule, = pd.read_csv(HERE.parent/folder/"rules.csv").query("mode=='joint' and cutoff==@monday").itertuples()
        trees.append(json.loads(rule.tree))
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    feedback = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    values = {}
    # Table digits are stored in descending significance for the four states.
    ids = np.arange(4096)
    for key in calendar.groups:
        days,members,paths,off,_,_ = fb.prev.options.cell(root,key,calendar,feedback)
        rr = np.arange(len(days))
        with np.load(root/"e641_guarded_midpoint"/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as archive:
            np.testing.assert_array_equal(days,archive["day"])
            np.testing.assert_array_equal(members,archive["member"])
            code, signal = archive["code"],archive["signals"]
        minute = np.where(code,15+6*((code-1)//3),2)
        raw = np.stack([sense(paths[0,i],t) for i,t in enumerate(minute)])
        lo,hi,mid = signal[:,4:].T
        gaps = np.nan_to_num(np.rint(np.stack((mid-lo,hi-mid),axis=1)))
        first = [nearest(raw,centers.query("minute==45")), leaves(raw,trees[0]),
                 leaves(np.column_stack((raw,gaps)),trees[1])]
        follow = np.stack([nearest(np.stack([sense(paths[p,i],t+1) for i,t in enumerate(minute)]),
                                   centers.query("minute==60")) for p in (0,2,4)])
        programs = []
        for states in first:
            parent = (ids[:,None]//16//(4**(3-states)))%4
            reached = follow[np.minimum(parent,2),rr]
            action = 2*parent+((ids[:,None]%16 >> (3-reached))&1)
            programs.append(np.where(parent==3,9,action))
        arms = np.concatenate(programs)
        for end in policy.first.ENDS:
            def aggregate(trace):
                a,n,o = np.moveaxis(trace[...,:end,:],-1,0)
                return np.stack([a.sum(axis=-1)/4, 15*(n>4).sum(axis=-1),
                                 15*(o>2).sum(axis=-1), n.mean(axis=-1)],axis=-1)
            base = aggregate(off).mean(axis=0)
            effect = aggregate(paths)[arms,rr].mean(axis=1)-base
            effect[:,0] *= 100/base[0]
            for field, value in zip(FIELDS,effect.T):
                values[(*key,end,field)] = value
    return values


def verify(root):
    direct = rebuild(root)
    by = ["scope","seeds"]
    read = lambda name: pd.read_csv(HERE/f"{name}.csv", dtype={"seeds":str})
    weights = read("weights").groupby(by)
    certificates = read("conditions").groupby(by)
    bounds = read("bounds").set_index(by)
    assert len(certificates)==len(bounds)==len(weights)==93 and bounds.index.is_unique
    for (scope,seeds),g in certificates:
        cert = bounds.loc[(scope,seeds)]
        mix = weights.get_group((scope,seeds))
        columns = mix.partition.map({s:4096*i for i,s in enumerate(PARTITIONS)})+mix.table
        assert columns.is_unique and mix.weight.min()>=0 and g.dual.min()>=-1e-8
        np.testing.assert_allclose([sum(mix.weight),sum(g.dual)],1,atol=1e-8)
        ix = list(g[policy.KEY+["end","field"]].itertuples(index=False,name=None))
        assert len(set(ix))==len(ix)==len(set(g.seed))*len(set(g.stage))*16
        assert set(g.seed)==set(map(int,seeds.split("|")))
        assert set(g.stage)==({"fit","check"} if scope=="both" else {scope})
        a = np.stack([direct[k] for k in ix])
        limits = g.field.map(dict(zip(FIELDS,policy.LIMIT))).to_numpy()
        scales = g.field.map(dict(zip(FIELDS,policy.SCALE))).to_numpy()
        normalized = (a-limits[:,None])/scales[:,None]
        measured = a[:,columns]@mix.weight
        np.testing.assert_allclose(measured,g.expected,atol=1e-8,rtol=0)
        hi = ((measured-limits)/scales).max()
        lo = (g.dual.to_numpy()@normalized).min()
        single = normalized.max(axis=0).min()
        np.testing.assert_allclose([hi,lo,single],[cert.upper,cert.lower,cert.single_violation],atol=1e-7,rtol=0)
        assert (hi<=1e-8) if cert.feasible else (lo>1e-8)
        assert cert.single==(single<=1e-8)
    print("Verified 93 certificates for 12,288 tables using raw trajectories.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
