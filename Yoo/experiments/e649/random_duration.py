"""Evaluate the exact expectation of exchanging durations within date and direction."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from endpoint import HERE,PROJECT,STEPS,policy,pi,previous,simulate,validate,durations,offsets
from score_duration import physical

EXTRA = PROJECT+"_duration_control"


def weights(days,sign,endpoint):
    allocation = np.zeros((len(days),STEPS+1))
    groups = pd.DataFrame({"day":days,"sign":sign}).groupby(["day","sign"]).indices
    for group in groups.values():
        count = np.bincount(endpoint[group],minlength=STEPS+1)
        allocation[group] = count/len(group)
        np.testing.assert_allclose(allocation[group].sum(axis=0),count)
    return allocation


def extra_plans(required,counts):
    missing = [sorted(set(np.flatnonzero(w))-set(available)) for w,available in zip(required,counts.T)]
    return np.array([[v[j] if j<len(v) else c for v,c in zip(missing,counts[1])]
                     for j in range(max(map(len,missing)))],int).reshape(-1,len(missing))


def run(root,seed,pilot):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    decisions = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    study = pi.HistoricalStudy(seed,root/EXTRA)
    pi.calendar_windows(study,("fit","check"))
    for stage in ("fit","check"):
        for world in ("refit","raw"):
            key = seed,stage,world
            day,member,code,_,_,_,_,ref = previous.context(root,key,calendar,decisions)
            file = f"{stage}_{world}.npz"
            source = root/PROJECT/f"s{seed}"/file
            digest = sha256(source.read_bytes()).hexdigest()
            with np.load(source) as f:
                paths,counts = f["paths"],f["counts"]
                for k,v in (("day",day),("member",member),("code",code)):
                    np.testing.assert_array_equal(f[k],v)
            sign,endpoint = durations(paths[0],code)
            required = weights(day,sign,endpoint)
            plans = extra_plans(required,counts)
            dest = study.out/file
            if dest.exists():
                with np.load(dest) as f:
                    np.testing.assert_array_equal(f["plans"],plans)
                    np.testing.assert_array_equal(f["source_hash"],digest)
                    more,audits = f["paths"],f["audits"]
            else:
                more,audits = [],[]
                for plan in plans:
                    path,audit,n = simulate(study,key,code,ref,"rotated",plan)
                    np.testing.assert_array_equal(plan,n)
                    more.append(path)
                    audits.append(audit)
                more = np.asarray(more).reshape((-1,*ref.shape))
                audits = np.asarray(audits).reshape((-1,*ref.shape))
            for plan,path,audit in zip(plans,more,audits):
                validate(path,audit,plan,code,ref,sign)
                common = np.arange(120)<(offsets(code)+plan)[:,None]
                np.testing.assert_array_equal(path[common],paths[0][common])
            all_n = np.concatenate((counts,plans))
            all_paths = np.concatenate((paths,more))
            for i,required_row in enumerate(required):
                for n in np.flatnonzero(required_row):
                    eligible = all_paths[all_n[:,i]==n,i]
                    assert len(eligible)
                    for path in eligible[1:]:
                        np.testing.assert_array_equal(path,eligible[0])
            if not dest.exists():
                pi.publish(dest,source_hash=digest,plans=plans,paths=more,audits=audits)
            print(*key,"duration control verified",len(plans),flush=True)
            if pilot:
                return


def report(root):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    frozen = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    rows,checks = [],[]
    for key in calendar.groups:
        day,member,code,off,_,_,_,ref = previous.context(root,key,calendar,frozen)
        suffix = Path(f"s{key[0]}")/f"{key[1]}_{key[2]}.npz"
        source = root/PROJECT/suffix
        more = root/EXTRA/suffix
        checks.append(f"{sha256(more.read_bytes()).hexdigest()}  {EXTRA}/{suffix}")
        with np.load(source) as f,np.load(more) as m:
            assert m["source_hash"].item()==sha256(source.read_bytes()).hexdigest()
            np.testing.assert_array_equal(day,f["day"])
            paths = np.concatenate((f["paths"],m["paths"]))
            counts = np.concatenate((f["counts"],m["plans"]))
        sign,endpoint = durations(paths[0],code)
        weight = weights(day,sign,endpoint)
        for end in policy.first.ENDS:
            cost = np.stack([physical(p,end) for p in paths])
            total = np.zeros(4)
            direct = np.zeros(4)
            for i in range(len(day)):
                for n in np.flatnonzero(weight[i]):
                    a = np.flatnonzero(counts[:,i]==n)[0]
                    total += weight[i,n]*cost[a,i]
                group = (day==day[i]) & (sign==sign[i])
                direct += np.mean([cost[np.flatnonzero(counts[:,i]==n)[0],i] for n in endpoint[group]],axis=0)
            np.testing.assert_allclose(direct,total,atol=1e-7,rtol=0)
            neutral = physical(off,end).mean(axis=0)
            values = total/len(day)-neutral
            saving = -100*values[0]/neutral[0]
            half = saving>=.5-1e-9 and (values[1:]<=policy.LIMIT[1:]+1e-9).all()
            rows.append(dict(zip(policy.KEY,key))|dict(end=end,saving=saving,half=half,extra_runs=len(counts)-3)
                        |dict(zip(policy.first.FIELDS,values)))
    table = pd.DataFrame(rows)
    table.to_csv(HERE/"matched_expectation.csv",index=False)
    (HERE/"duration_control.sha256").write_text("\n".join(checks)+"\n")
    print(table.groupby(["stage","end"]).half.sum())


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    if args.seed is None:
        report(args.root)
    else:
        run(args.root,args.seed,args.pilot)
