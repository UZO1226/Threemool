"""Compare measured stopping against fixed and same-date rotated correction durations."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from endpoint import HERE,PROJECT,STEPS,MODES,previous,policy,offsets,durations,rotate,validate


def physical(trace,end):
    air,nh,do = trace[:,:end].transpose(2,0,1)
    return np.column_stack((air.sum(axis=1)/4,15*(nh>4).sum(axis=1),15*(do>2).sum(axis=1),nh.mean(axis=1)))


def run(root,pilot):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    frozen = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    old = pd.read_csv(HERE.parent/"e647/metrics.csv").query("method=='both'").set_index(policy.KEY+["end"])
    reports,events,hashes = [],[],[]
    bounds,choices = [],[]
    for key in calendar.groups:
        if pilot and key!=(11,"fit","refit"):
            continue
        day,member,code,neutral,_,parent,bit,ref = previous.context(root,key,calendar,frozen)
        rel = Path(PROJECT)/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz"
        hashes.append(f"{sha256((root/rel).read_bytes()).hexdigest()}  {rel}")
        with np.load(root/rel) as f:
            for col,v in (("day",day),("member",member),("parent",parent),("bit",bit),("code",code)):
                np.testing.assert_array_equal(f[col],v)
            paths,audits,counts = (f[col] for col in ("paths","audits","counts"))
        tag = dict(zip(policy.KEY,key))
        direction,stop = durations(paths[0],code)
        rotated = rotate(day,member,direction,stop)
        np.testing.assert_array_equal(counts,np.stack((STEPS*(direction!=0),stop,rotated)))
        steps = [validate(path,audit,n,code,ref,direction) for path,audit,n in zip(paths,audits,counts)]
        for i in np.flatnonzero(code):
            t = offsets(code)[i]
            events.append(tag|dict(day=day[i],member=member[i],nh=float(ref[i,t-1,1]),direction=direction[i],
                        endpoint_slots=stop[i],rotated_slots=rotated[i],fixed_edits=steps[0][i],
                        endpoint_edits=steps[1][i],rotated_edits=steps[2][i],
                        stop_changed_supply=bool((paths[0,i,:,0]!=paths[1,i,:,0]).any()),
                        rotation_changed_supply=bool((paths[1,i,:,0]!=paths[2,i,:,0]).any())))
        alternatives = np.stack((ref,paths[0],paths[1]))
        edits = (alternatives!=ref).any(axis=(2,3)).T
        costs = policy.first.prefix.step.capacity.contributions(alternatives,neutral)
        chosen,minimum = policy.first.prefix.omissions.solve(costs,edits)
        terms = []
        for end in policy.first.ENDS:
            base = physical(neutral,end)
            part = (np.stack([physical(path,end) for path in alternatives],axis=1)-base[:,None])/len(day)
            part[...,0] *= 100/base[:,0].mean()
            terms.append(part)
        independent = np.concatenate(terms,axis=2)
        assert policy.first.verify.replacements(independent,np.ones_like(edits),edits)==minimum
        bounds.append(tag|dict(possible=chosen is not None,min_changes=minimum))
        if chosen is not None:
            assert (independent[np.arange(len(day)),chosen].sum(axis=0)<=np.tile(policy.LIMIT,2)+1e-8).all()
            choices.extend(tag|dict(day=d,member=m,arm=a) for d,m,a in zip(day,member,chosen))
        for end in policy.first.ENDS:
            base = physical(neutral,end).mean(axis=0)
            for mode,path in zip(("base",*MODES),(ref,*paths)):
                cost = physical(path,end).mean(axis=0)
                delta = cost-base
                np.testing.assert_allclose(cost,policy.first.costs(path,end).mean(axis=0),atol=1e-9,rtol=0)
                saving = -100*delta[0]/base[0]
                half = saving>=.5-1e-9 and (delta[1:]<=policy.LIMIT[1:]+1e-9).all()
                reports.append(tag|dict(mode=mode,end=end,saving=saving,half=half)|dict(zip(policy.first.FIELDS,delta)))
                if mode=="base":
                    line = old.loc[(*key,end)]
                    np.testing.assert_allclose(np.r_[delta,saving],line[policy.first.FIELDS+["saving"]].to_numpy(float),atol=1e-8,rtol=0)
    metrics = pd.DataFrame(reports)
    if pilot:
        print(metrics[["mode","end","saving","nh","do","half"]].to_string(index=False))
        print(pd.DataFrame(events)[["fixed_edits","endpoint_edits","rotated_edits","stop_changed_supply"]].sum())
        return
    seeds = metrics.groupby(["mode","seed","stage"]).half.all().unstack("stage")
    seeds["joint"] = seeds.all(axis=1)
    print(metrics.groupby(["mode","stage","end"]).half.sum().unstack(["stage","end"]))
    print(seeds.groupby("mode").sum())
    for name,data in (("metrics",metrics),("by_seed",seeds.reset_index()),("events",events),("bounds",bounds),("choices",choices)):
        pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)
    (HERE/"trajectories.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
