"""Replay completed-date balances separately for each plant and ensemble member."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e421"))
import veto

contrast,prior = veto.contrast,veto.prior
IDS = contrast.ALLOWED
ENDS = np.array([95,120])
UNIT = np.tile([1.,15.,15.,.05],(2,1))
UNIT[:,0] = .005*prior.pi.AIR_MAX*.25*ENDS
NAMES = tuple(prior.capacity.report.MEASURES)


def difference(values, neutral):
    delta = values-neutral
    delta[...,0] += .005*neutral[...,0]
    delta[...,3] -= .05
    return delta/UNIT


def choose(scores, masks=IDS):
    violation = np.maximum(scores.max(axis=(1,2)),0)
    ids = np.flatnonzero(violation<=violation.min()+1e-10)
    air = scores[ids,:,0].max(axis=1)
    tied = ids[air<=air.min()+1e-10]
    return min(tied,key=lambda i:(int(masks[i]).bit_count(),masks[i]))


def bank(root,seed):
    dates,inputs,outs = [],[],[]
    for world in prior.pi.WORLDS:
        for path in sorted((root/"e409_frozen_costs"/f"s{seed}"/world).glob("*.npz")):
            with np.load(path) as f:
                active = f["code"]>0
                dates.extend(f["day"][active])
                inputs.extend(f["before"][active])
                outs.extend(f["neutral"][active])
    return np.array(dates,dtype="datetime64[D]"),np.array(inputs),np.array(outs)


def references(case,historical,truth):
    hdays,hx,hy = historical
    days = np.array(case.day,dtype="datetime64[D]")
    unique = np.unique(days)
    adjacent = np.timedelta64(1,"D")
    permitted = ~np.isin(hdays, np.concatenate([unique-adjacent,unique,unique+adjacent]))
    active = case.code>0
    before = prior.policy.signals(case.paths[0],case.code)["before"]
    estimated = truth.copy()
    count = np.zeros(len(days),int)
    last = np.full(len(days),"",dtype="U10")
    for i in np.flatnonzero(active):
        eligible = permitted & (hdays+np.timedelta64(1,"D")<days[i])
        if not eligible.any():
            # All interventions start at transition 12 or later.
            prefix = case.paths[0,i,:12]
            np.testing.assert_array_equal(case.paths[:,i,:12],np.broadcast_to(prefix,(16,12,3)))
            estimated[i,:,0] = .25*ENDS*prefix[:,0].mean()
            estimated[i,:,1] = 15*ENDS*(prefix[:,1]>4).mean()
            estimated[i,:,2] = 15*ENDS*(prefix[:,2]>2).mean()
            estimated[i,:,3] = prefix[:,1].mean()
            continue
        ix=np.flatnonzero(eligible)
        dates=hdays[ix]
        scale=hx[ix].std(axis=0)
        scale[scale<1e-8]=1.
        distance=np.square((hx[ix]-before[i])/scale).sum(axis=1)
        ranked=ix[np.argsort(distance,kind="stable")]
        _,first=np.unique(hdays[ranked],return_index=True)
        picks=ranked[np.sort(first)[:5]]
        last[i]=str(hdays[picks].max())
        count[i]=len(picks)
        estimated[i]=hy[picks].mean(axis=0)
    return estimated,count,last


def timeline(days,active,options,neutral,estimate,current,carry):
    order=np.argsort(days,kind="stable")
    assert (np.diff(days[order])>=np.timedelta64(2,"D")).all()
    memory=np.zeros((2,4))
    ids=np.zeros(len(days),int)
    start=np.zeros((len(days),2,4))
    finish=start.copy()
    for row in order:
        start[row]=memory
        ref=neutral[row] if current=="exact" else estimate[row]
        # Inactive days have one action. Their completed outcome is used only upon settlement.
        pick=choose(difference(options[row],ref)+memory) if active[row] else 0
        ids[row]=pick
        if carry!="reset":
            settled=neutral[row] if carry=="exact" else estimate[row]
            memory=memory+difference(options[row,pick],settled)
        finish[row]=memory
    return ids,start,finish


def run(root,seed,stage,historical,records,smoke):
    for world in prior.pi.WORLDS:
        case=prior.load(root,seed,stage,world)
        day=np.array(case.day,dtype="datetime64[D]")
        cost=contrast.physical(case.paths[IDS]).swapaxes(0,1)
        neutral=contrast.physical(case.neutral)
        estimated,count,last=references(case,historical,neutral)
        for i in range(len(day)):
            records["references"].append(dict(seed=seed,stage=stage,world=world,day=str(day[i]),member=case.member[i],
                                              active=bool(case.code[i]),n=count[i],last=last[i],
                                              **{f"{key}_{end}":estimated[i,j,k]-neutral[i,j,k]
                                                 for j,end in enumerate(ENDS) for k,key in enumerate(NAMES)}))
        for current in ("exact","estimated"):
            for carry in ("reset","exact","estimated"):
                chosen=np.full(len(day),-1,int)
                tag=dict(seed=seed,stage=stage,world=world,current=current,carry=carry)
                for member in np.unique(case.member):
                    rows=np.flatnonzero(case.member==member)
                    assert len(rows)==12
                    args=(day[rows],case.code[rows]>0,cost[rows],neutral[rows],estimated[rows])
                    ids,start,finish=timeline(*args,current,carry)
                    chosen[rows]=ids
                    if smoke:
                        chronology=np.argsort(day[rows])
                        future=chronology[6:]
                        alt=[v.copy() for v in args]
                        for v in alt[2:]:
                            v[future] += 27.
                        test=timeline(*alt,current,carry)
                        for actual,ref in zip(test,(ids,start,finish)):
                            np.testing.assert_array_equal(actual[chronology[:6]],ref[chronology[:6]])
                    settled=neutral[rows] if carry=="exact" else estimated[rows]
                    if carry!="reset":
                        np.testing.assert_allclose(finish[np.argmax(day[rows])],
                                                   difference(cost[rows,ids],settled).sum(axis=0),atol=1e-9)
                    for l,i in enumerate(rows):
                        records["routes"].append(dict(**tag,day=str(day[i]),member=member,mask=IDS[ids[l]],
                                                      **{f"prior_{key}_{end}":start[l,j,k]
                                                         for j,end in enumerate(ENDS) for k,key in enumerate(NAMES)},
                                                      **{f"settled_{key}_{end}":finish[l,j,k]
                                                         for j,end in enumerate(ENDS) for k,key in enumerate(NAMES)}))
                assert (chosen>=0).all()
                trace=case.paths[IDS[chosen],np.arange(len(day))]
                measured=contrast.physical(trace).mean(axis=0)
                np.testing.assert_allclose(cost[np.arange(len(day)),chosen].mean(axis=0),measured,atol=1e-9)
                for j,end in enumerate(ENDS):
                    stats=veto.stats(measured[j],neutral.mean(axis=0)[j])
                    records["metrics"].append(dict(**tag,end=end,**stats))
    print(seed,stage,"verified independently settled dates",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    assert IDS[choose(np.zeros((len(IDS),2,4)))]==0
    rec={k:[] for k in ("metrics","routes","references")}
    for seed in ([10] if args.smoke else range(10,15)):
        historical=bank(args.root,seed)
        for stage in (["fit"] if args.smoke else ("fit","check")):
            run(args.root,seed,stage,historical,rec,args.smoke)
    if not args.smoke:
        for key,rows in rec.items():
            out=pd.DataFrame(rows)
            out.to_csv(HERE/f"{key}.csv",index=False)
            if key=="metrics":
                out.groupby(["seed","current","carry","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
