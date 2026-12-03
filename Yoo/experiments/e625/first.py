"""Measure how many learned first deliveries must change for the joint endpoint target."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e624 import prefix, verify
from e623.verify import costs

KEY, ID = prefix.KEY, prefix.ID
FIELDS = prefix.prior.COLS
ENDS = prefix.step.phases.ENDS


def selected_ranks(g,column,ix,labels,live):
    assert g.set_index(ID).index.is_unique
    ordered=g.set_index(ID).reindex(ix)
    np.testing.assert_array_equal(ordered[column].notna(),live)
    selected=ordered[column].fillna(0).to_numpy(int)
    match=labels==selected[:,None]
    assert match.any(axis=1).all()
    return match.argmax(axis=1)


def count_edits(cost,independent,changed,rank,permit):
    width=cost.shape[1] if permit else cost.shape[1]//2
    allowed_cost=cost[:,:width]
    penalty=changed[:,:width]
    pick,minimum=prefix.omissions.solve(allowed_cost,penalty)
    rr=np.arange(len(rank))
    order=np.tile(np.arange(width),(len(rank),1))
    order[:,0],order[rr,rank]=rank,np.zeros_like(rank)
    assert not penalty[rr,rank].any()
    check=verify.replacements(independent[rr[:,None],order],np.ones_like(penalty),penalty[rr[:,None],order])
    assert minimum==check
    if pick is not None:
        assert penalty[rr,pick].sum()==minimum
    return pick,minimum


def run(root,pilot):
    primary=pd.read_csv(HERE.parent/"e621"/"decisions.csv").groupby(KEY)
    robust=pd.read_csv(HERE.parent/"e622"/"decisions.csv").groupby(KEY)
    ref=pd.concat([pd.read_csv(HERE.parent/f"e{n}"/"metrics.csv").assign(source=n) for n in (621,622)])
    ref=ref.set_index(["source",*KEY,"method","end"])
    previous=pd.read_csv(prefix.HERE/"bounds.csv").set_index([*KEY,"locked","correction"])
    bounds,activity,witness,metrics=[],[],[],[]
    for key,record in primary:
        seed,stage,world=key
        if pilot and seed!=11:
            continue
        with np.load(root/prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            day,member,code,labels,neutral,original,adjusted=[f[k] for k in
                ("day","member","code","labels","neutral","original","adjusted")]
        live=code>0
        rr=np.arange(len(code))
        ix=pd.MultiIndex.from_arrays([day,member],names=ID)
        trace=np.concatenate((original,adjusted))
        t=np.where(live,15+6*((code-1)//3),0)
        flow=trace[:,rr,t,0].T
        np.testing.assert_array_equal(flow[:,:5],flow[:,5:])
        assert all(len(np.unique(row))<=2 for row in flow)
        ref_rank=np.zeros(len(rr),int)
        sources={"table":ref_rank,"low":flow[:,:5].argmin(axis=1),"high":flow[:,:5].argmax(axis=1)}
        for name,g in record.groupby("method"):
            sources[name]=selected_ranks(g,"selected",ix,labels,live)
        for name in ("gate","rerank"):
            sources[name]=selected_ranks(robust.get_group(key),name+"_action",ix,labels,live)
        cost=prefix.step.capacity.contributions(trace,neutral)
        direct=[]
        for end in ENDS:
            base=costs(neutral,end)
            diff=np.stack([costs(path,end)-base for path in trace],axis=1)/len(rr)
            diff[...,0]*=100/base[:,0].mean()
            direct.append(diff)
        independent=np.concatenate(direct,axis=2)
        for method,rank in sources.items():
            setting=dict(zip(KEY,key))|dict(method=method)
            observed=flow[rr,rank]
            changed=flow!=observed[:,None]
            switched=observed!=flow[:,0]
            activity.append(setting|dict(active=int(live.sum()),two_flows=int((np.ptp(flow,axis=1)>0).sum()),
                                menu_changes=int((labels[rr,rank]!=labels[:,0]).sum()),flow_changes=int(switched.sum())))
            if method not in ("low","high"):
                deployed=original[rank,rr]
                for end in ENDS:
                    base=prefix.prior.integrate(neutral,end)
                    delta=prefix.prior.integrate(deployed,end)-base
                    expected=ref.loc[(622 if method in ("gate","rerank") else 621,*key,method,end)]
                    np.testing.assert_allclose(np.r_[delta,-100*delta[0]/base[0]],expected[[*FIELDS,"saving"]].to_numpy(float),atol=1e-8,rtol=0)
            penalties={"all":changed}
            if method=="history":
                penalties.update(kept=changed & ~switched[:,None],switched=changed & switched[:,None])
            for permit in (False,True):
                for region,penalty in penalties.items():
                    pick,n=count_edits(cost,independent,penalty,rank,permit)
                    ids=setting|dict(correction=permit,region=region)
                    possible=pick is not None
                    assert possible==previous.loc[(*key,0,permit),"feasible"]
                    if method=="table":
                        assert (n==0)==previous.loc[(*key,1,permit),"feasible"]
                    bounds.append(ids|dict(unrestricted=possible,minimum=n,locked_possible=n==0))
                    if not possible:
                        continue
                    chosen=trace[pick,rr]
                    for end in ENDS:
                        base=prefix.prior.integrate(neutral,end)
                        delta=prefix.prior.integrate(chosen,end)-base
                        saving=-100*delta[0]/base[0]
                        assert saving>=.5-1e-8 and (delta[1:]<=np.array([0.,0.,.05])+1e-8).all()
                        metrics.append(ids|dict(end=end,saving=saving,**dict(zip(FIELDS,delta))))
                    for r in np.flatnonzero(live):
                        witness.append(ids|dict(day=day[r],member=member[r],initial_rank=rank[r],
                            rank=pick[r]%5,late=pick[r]>=5,first_flow=observed[r],chosen_flow=flow[r,pick[r]],
                            counted=penalty[r,pick[r]]))
    result=pd.DataFrame(bounds)
    indexed=result.pivot(index=[*KEY,"method","region"],columns="correction",values="minimum").fillna(np.inf)
    assert (indexed[True]<=indexed[False]).all()
    region=result.query("method=='history' and unrestricted").pivot(index=[*KEY,"correction"],columns="region",values="minimum")
    assert (region.kept+region.switched<=region["all"]).all()
    seeds=result.query("region=='all'").groupby(["method","correction","seed","stage"]).locked_possible.all().reset_index()
    print(seeds.groupby(["method","correction","seed"]).locked_possible.all().groupby(["method","correction"]).sum().unstack().to_string())
    if not pilot:
        for name,data in (("bounds",result),("by_seed",seeds),("activity",activity),("metrics",metrics),("witness",witness)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.pilot)
