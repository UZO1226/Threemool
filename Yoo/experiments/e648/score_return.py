"""Score bounded handovers and independently check their opportunity bound."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from return_flow import HERE, PROJECT, context, first, policy, validate


def run(root,pilot=False):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    decisions = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    old = pd.read_csv(HERE.parent/"e647/metrics.csv").query("method=='both'").set_index(policy.KEY+["end"])
    scores, forks, bounds, witness, hashes = [],[],[],[],[]
    for key in sorted(calendar.groups):
        if pilot and key!=(11,"fit","refit"):
            continue
        day,member,code,off,_,parent,bit,ref = context(root,key,calendar,decisions)
        name = Path(PROJECT)/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz"
        hashes.append(f"{sha256((root/name).read_bytes()).hexdigest()}  {name}")
        with np.load(root/name) as loaded:
            for col,v in (("day",day),("member",member),("code",code),("parent",parent),("bit",bit)):
                np.testing.assert_array_equal(loaded[col],v)
            changes,signals = loaded["traces"],loaded["signals"]
        tag = dict(zip(policy.KEY,key))
        arms = np.concatenate((ref[None],changes))
        rr = np.arange(len(day))
        for k,w in enumerate((.5,1.)):
            validate(changes[k],signals[k],ref,code,w)
            live = np.flatnonzero(code)
            previous,base,goal,sent = signals[k,live].T
            for i,r in enumerate(live):
                forks.append(tag|dict(day=day[r],member=member[r],weight=w,previous=previous[i],base=base[i],
                                      target=goal[i],sent=sent[i]))
        changed = (arms!=ref).any(axis=(2,3)).T
        terms, physical, neutral = [], [], []
        for end in first.ENDS:
            v = np.stack([first.costs(a,end) for a in arms],axis=1)
            base = first.costs(off,end)
            physical.append(v)
            neutral.append(base.mean(axis=0))
            scaled = (v-base[:,None])/len(day)
            scaled[...,0] *= 100/base[:,0].mean()
            terms.append(scaled)
        independent = np.concatenate(terms,axis=2)
        costs = first.prefix.step.capacity.contributions(arms,off)
        select,n = first.prefix.omissions.solve(costs,changed)
        confirm = first.verify.replacements(independent,np.ones_like(changed),changed)
        assert confirm==n
        possible = select is not None
        bounds.append(tag|dict(possible=possible,min_changes=n))
        options = {label:np.full(len(day),a) for a,label in enumerate(("base","half","full"))}
        if possible:
            options["oracle"] = select
            for d,m,a in zip(day,member,select):
                witness.append(tag|dict(day=d,member=m,arm=a))
        for label,ranks in options.items():
            for j,end in enumerate(first.ENDS):
                v = physical[j][rr,ranks].mean(axis=0)-neutral[j]
                saving = -100*v[0]/neutral[j][0]
                half = saving>=.5-1e-9 and (v[1:]<=policy.LIMIT[1:]+1e-9).all()
                change = physical[j][rr,ranks].mean(axis=0)-physical[j][:,0].mean(axis=0)
                scores.append(tag|dict(mode=label,end=end,saving=saving,half=half)|dict(zip(first.FIELDS,v))
                              |dict(zip(("vs_base_"+f for f in first.FIELDS),change)))
                if label=="base":
                    expected = old.loc[(*key,end)]
                    np.testing.assert_allclose(np.r_[v,saving],expected[first.FIELDS+["saving"]].to_numpy(float),rtol=0,atol=1e-8)
                if label=="oracle":
                    assert half
    table = pd.DataFrame(scores)
    if pilot:
        print(table[["mode","end","saving","nh","do","half"]].to_string(index=False))
        return
    grouped = table.query("mode!='oracle'").groupby(["mode","seed","stage"]).half.all().unstack("stage")
    oracle = pd.DataFrame(bounds).assign(mode="oracle").groupby(["mode","seed","stage"]).possible.all().unstack("stage")
    seeds = pd.concat((grouped,oracle))
    seeds["joint"] = seeds.all(axis=1)
    print(table.groupby(["mode","stage","end"]).half.sum().unstack(["stage","end"]))
    print(seeds.groupby("mode").sum())
    for name,v in (("metrics",table),("by_seed",seeds.reset_index()),("bounds",bounds),("forks",forks),("witness",witness)):
        pd.DataFrame(v).to_csv(HERE/f"{name}.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    run(Path(sys.argv[1]),"--pilot" in sys.argv[2:])
