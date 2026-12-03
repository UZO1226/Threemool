"""Evaluate a second decision and audit witnesses in original physical units."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from follow import HERE,PROJECT,first,prev,endpoints,validate


def load(root,key,dec):
    seed,stage,world = key
    days,members,code,bits,ends,refs,off = prev.source(root,*key,dec)
    suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
    with np.load(root/prev.PROJECT/suffix) as f:
        mid = f["trace"]
    with np.load(root/PROJECT/suffix) as f:
        pair = f["pair"]
        for k,v in (("day",days),("member",members),("code",code)):
            np.testing.assert_array_equal(f[k],v)
    parents = np.concatenate((refs,mid[None]))
    tr = np.concatenate((endpoints(root,key,bits,code),pair))
    for j in range(3):
        validate(tr[2*j:2*j+2],parents[j],code)
    return days,members,code,off,parents,tr


def run(root):
    dec = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(first.KEY)
    old = pd.read_csv(prev.HERE/"bounds.csv").set_index(first.KEY+["width"])
    bounds, metrics, witness, forks, hashes = [], [], [], [], []
    for key in dec.groups:
        days,members,code,off,parents,tr = load(root,key,dec)
        seed,stage,world = key
        file = Path(f"s{seed}")/f"{stage}_{world}.npz"
        hashes.append(f"{sha256((root/PROJECT/file).read_bytes()).hexdigest()}  {PROJECT}/{file}")
        tag = dict(zip(first.KEY,key))
        rr = np.arange(len(days))
        t = np.where(code,16+6*((code-1)//3),0)
        for parent in range(3):
            lo,hi = tr[2*parent:2*parent+2,rr,t,0]
            forks.append(tag|dict(parent=parent,eligible=int((hi>lo).sum())))
        for tail,paths in (("base",parents),("free",tr)):
            cost = first.prefix.step.capacity.contributions(paths,off)
            direct = []
            for j,end in enumerate(first.ENDS):
                base = first.costs(off,end)
                delta = np.stack([first.costs(path,end)-base for path in paths],axis=1)
                for a,v in enumerate(delta.mean(axis=0)):
                    saving = -100*v[0]/base[:,0].mean()
                    passed = saving>=.5-1e-9 and (v[1:]<=np.array([0,0,.05])+1e-9).all()
                    metrics.append(tag|dict(tail=tail,arm=a,end=end,saving=saving,half=passed)|dict(zip(first.FIELDS,v)))
                delta[...,0] *= 100/base[:,0].mean()
                direct.append(delta/len(rr))
            direct = np.concatenate(direct,axis=2)
            per = 2 if tail=="free" else 1
            for first_count in (2,3):
                n = first_count*per
                new = np.ones((len(rr),n),bool)
                for a in range(n):
                    new[:,a] = np.logical_and.reduce([(paths[a]!=q).any(axis=(1,2)) for q in paths[:2*per]])
                selected,minimum = first.prefix.omissions.solve(cost[:,:n],new)
                check = first.verify.replacements(direct[:,:n],np.ones_like(new),new)
                assert minimum==check
                if tail=="base":
                    known = old.loc[(*key,first_count)]
                    assert known.possible==(selected is not None)
                    assert (pd.isna(known.min_new) and minimum is None) or known.min_new==minimum
                row = tag|dict(tail=tail,first_count=first_count,possible=selected is not None,min_mid=minimum)
                if tail=="free":
                    changed = np.stack([(paths[a]!=parents[a//2]).any(axis=(1,2)) for a in range(n)],axis=1)
                    alt, edits = first.prefix.omissions.solve(cost[:,:n],changed)
                    assert (alt is None)==(selected is None)
                    # The replacement formulation starts at option zero without charging it.
                    # Put each path's base-compatible lower/upper arm at position zero first.
                    baseline = (~changed).argmax(axis=1)
                    assert not changed[rr,baseline].any()
                    order = np.argsort(np.arange(n)[None,:]!=baseline[:,None],axis=1,kind="stable")
                    confirm = first.verify.replacements(direct[rr[:,None],order],np.ones_like(changed),
                                                        changed[rr[:,None],order])
                    assert edits==confirm
                    assert (edits==0)==old.loc[(*key,first_count),"possible"]
                    if alt is not None:
                        assert changed[rr,alt].sum()==edits and (direct[rr,alt].sum(axis=0)<=np.tile([-.5,0,0,.05],2)+1e-8).all()
                    row["min_follow"] = edits
                bounds.append(row)
                if selected is None:
                    continue
                assert new[rr,selected].sum()==minimum
                for end in first.ENDS:
                    base = first.costs(off,end).mean(axis=0)
                    v = first.costs(paths[selected,rr],end).mean(axis=0)-base
                    assert -100*v[0]/base[0]>=.5-1e-8 and (v[1:]<=np.array([0,0,.05])+1e-8).all()
                for d,m,a in zip(days,members,selected):
                    witness.append(tag|dict(tail=tail,first_count=first_count,day=d,member=m,arm=a))
    table = pd.DataFrame(bounds)
    wide = table.pivot(index=first.KEY,columns=["first_count","tail"],values="possible")
    for k in (2,3):
        assert (wide[k,"base"]<=wide[k,"free"]).all()
    for t in ("base","free"):
        assert (wide[2,t]<=wide[3,t]).all()
    seeds = table.groupby(["first_count","tail","seed","stage"]).possible.all().unstack("stage")
    seeds["joint"] = seeds.all(axis=1)
    print(seeds.groupby(["first_count","tail"]).sum())
    for name,data in (("bounds",table),("seeds",seeds.reset_index()),("metrics",metrics),("witness",witness),("forks",forks)):
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    run(Path(sys.argv[1]))
