"""Replay a frozen as-of horizon policy and apply limited feedback after its horizon."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e475"))
import dose

pi=dose.pi
PROJECT="e488_late_air_feedback"
SOURCE="e484_guarded_three_hour_cost"
CAP={"original":0,"high_one":1,"ready_four":4,"high_four":4}


def simulate(study,stage,world,code,mask,method):
    start=np.where(code>0,12+6*((code-1)//3),120)
    reference=np.full(len(code),np.nan)
    used=np.zeros(len(code),int)
    selected=np.zeros((len(code),120),bool)
    def choose(t,obs,log,base,goal,proposal,accepted):
        slot=t-start-2
        at_decision=slot==0
        if at_decision.any():
            reference[at_decision]=(log[-1][at_decision,0]+log[-2][at_decision,0])/2
        high=(mask&(1<<np.clip(slot,0,3)))!=0
        action=((t==start)&(proposal<base)) | ((slot>=0)&(slot<4)&np.where(high,proposal>base,proposal<base))
        late=(slot>=12)&(t<95)&(used<CAP[method])
        if late.any():
            nh=obs[:,0]
            prev=log[-2][:,1].astype(np.float32)
            np.testing.assert_array_equal(nh[late],log[-1][late,1].astype(np.float32))
            take=late & accepted & (proposal<base) & (nh<=4) & (nh<=prev)
            if method!="ready_four":
                take &= base>reference
            used[:]+=take
            selected[:,t]=take
            action|=take
        return action
    trace,audit=pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,recovery_switch=choose)
    return trace,audit,selected


def check(trace,audit,selected,reference,code,method):

    start=np.where(code>0,12+6*((code-1)//3),120)
    day=np.arange(120)[None,:]
    late=(day>=start[:,None]+14)&(day<95)
    assert (selected.sum(1)<=CAP[method]).all() and (~selected|late).all()
    base,goal,proposal=audit.transpose(2,0,1)
    actual=trace[:,:,0]
    for i,s in enumerate(start):
        prior=np.flatnonzero(selected[i])
        first=int(prior[0]) if len(prior) else 120
        np.testing.assert_array_equal(trace[i,:first],reference[i,:first])
        if s==120:
            continue
        ref=trace[i,s:s+2,0].mean()
        count=0
        for t in range(s+14,95):
            nh,prev=trace[i,[t-1,t-2],1].astype(np.float32)
            delta=proposal[i,t]-base[i,t]
            request=np.clip(goal[i,t]-base[i,t],-pi.LIMIT,pi.LIMIT)
            allowed=delta<0 and delta>=request and request<0
            eligible=nh<=4 and nh<=prev and (method=="ready_four" or base[i,t]>ref)
            take=allowed and eligible and count<CAP[method]
            assert take==selected[i,t]
            assert actual[i,t]==(proposal[i,t] if take else base[i,t])
            count+=int(take)
    direct=np.where(selected,actual-base,0.)*.25
    # Prior to the late window, the parent itself deliberately uses nonbaseline actions.
    total=.25*(actual-reference[:,:,0])
    post=day>=start[:,None]+14
    other=np.where(post,base-reference[:,:,0],0.)*.25
    np.testing.assert_allclose(total,direct+other,rtol=0,atol=1e-8)
    assert np.isfinite(other).all()
    for i,t in zip(*np.where(selected)):
        assert abs(direct[i,t])<=.25*pi.LIMIT and direct[i,t]<0
    for end in (95,120):
        np.testing.assert_allclose(total[:,:end].sum(1),direct[:,:end].sum(1)+other[:,:end].sum(1),atol=1e-8,rtol=0)
    return dict(events=int(selected.sum()),paths=int(selected.any(1).sum()),direct_m3=direct.sum(1).mean(),
                other_day_m3=other[:,:95].sum(1).mean(),other_next_m3=other[:,95:].sum(1).mean(),
                carry_m3=total.sum(1).mean())


def measures(x,end):
    a,nh,do=x[:,:end].transpose(2,0,1)
    return np.array([a.sum(1).mean()*.25,15*(nh>4).sum(1).mean(),15*(do>2).sum(1).mean(),nh.mean()])


def run(root,seed,pilot,*,parent_method="three_hours",project=PROJECT,methods=tuple(CAP),
        simulate_fn=simulate,check_fn=check):
    study=pi.HistoricalStudy(seed,root/project)
    folder=f"s{seed}"
    records,activity=[],[]
    old=pd.read_csv(HERE.parent/"e484"/"metrics.csv").query("seed==@seed and method==@parent_method").set_index(
        ["stage","world","endpoint"])
    for stage in ("fit","check"):
        for world in pi.WORLDS:
            prefix=f"{stage}_{world}"
            with np.load(root/SOURCE/folder/f"{prefix}_{parent_method}.npz") as source,np.load(
                    root/"e416_four_flow_choices"/folder/f"{prefix}.npz") as tree,np.load(
                    root/"e325_overnight"/folder/stage/world/"neutral.npz") as off:
                day,member,code=(tree[k] for k in ("day","member","code"))
                for k,x in (("day",day),("member",member)):
                    np.testing.assert_array_equal(off[k],x)
                    np.testing.assert_array_equal(source[k],x)
                mask,parent=source["mask"],source["trace"]
                neutral=np.stack([off[k] for k in ("air","nh4","max_do")],axis=-1)
            for method in methods:
                trace,audit,selected=simulate_fn(study,stage,world,code,mask,method)
                stats=check_fn(trace,audit,selected,parent,code,method)
                ctx=dict(seed=seed,stage=stage,world=world,method=method)
                activity.append(dict(**ctx,**stats))
                if method=="original":
                    np.testing.assert_array_equal(trace,parent)
                for end,label in ((95,"day"),(120,"carry")):
                    base=measures(neutral,end)
                    diff=measures(trace,end)-base
                    pct=-100*diff[0]/base[0]
                    safe=(diff[1:]<=[1e-9,1e-9,.05+1e-9]).all()
                    records.append(dict(**ctx,endpoint=label,saving_pct=pct,safe=safe,half=safe and pct>=.5-1e-9,
                                        **dict(zip(("air","nh","do","mean_nh4"),diff))))
                    if method=="original":
                        row=old.loc[stage,world,label]
                        np.testing.assert_allclose([pct,*diff],row[["saving_pct","air","nh","do","mean_nh4"]].to_numpy(float),
                                                   rtol=0,atol=1e-8)
                if not pilot:
                    pi.publish(study.out/f"{prefix}_{method}.npz",day=day,member=member,code=code,mask=mask,
                               trace=trace,audit=audit,selected=selected)
            print(seed,stage,world,"verified late feedback against the stored parent",flush=True)
            if pilot:
                assert activity[-1]["events"]>0
                return
    pd.DataFrame(records).to_csv(study.out/"metrics.csv",index=False)
    pd.DataFrame(activity).to_csv(study.out/"activity.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        for name in ("metrics","activity"):
            d=pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            d.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    else:
        run(a.root,a.seed,a.pilot)
