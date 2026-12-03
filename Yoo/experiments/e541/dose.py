"""Run the frozen 45-minute feedback program under new guarded correction magnitudes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e536 import policies
from e536.verify_signals import allowed_action

pi = policies.fb.pi
PROJECT = "e541_feedback_magnitude"
GAINS = {"full": (1., 1.), "half_cut": (.5, 1.), "half_raise": (1., .5),
         "half_both": (.5, .5), "half_frozen": (.5, .5)}


def program(root, folder, stage, world):
    name = f"{stage}_{world}"
    with np.load(root/"e416_four_flow_choices"/folder/f"{name}.npz") as f:
        day, member, code = (f[k] for k in ("day","member","code"))
    with np.load(root/"e496_cross_policy_costs"/folder/f"{name}_close.npz") as f:
        initial = f["mask"]
        np.testing.assert_array_equal(f["day"],day)
        np.testing.assert_array_equal(f["member"],member)
    with np.load(root/policies.PROJECT/folder/f"{name}_all.npz") as f:
        original, trace = f["mask"], f["trace"]
        np.testing.assert_array_equal(f["day"],day)
        np.testing.assert_array_equal(f["member"],member)
    log = pd.read_csv(root/policies.PROJECT/folder/"decisions.csv").query(
        "method=='all' and stage==@stage and world==@world").set_index(["day","member"])
    r = np.flatnonzero(code)
    log = log.loc[list(zip(day[r],member[r]))]
    np.testing.assert_array_equal(log.original,initial[r])
    np.testing.assert_array_equal(log.chosen,original[r])
    state = {}
    for col in ("parent","at45","at60","rule60","rule75","neighbors"):
        v = initial.copy() if col in ("parent","at45","at60") else np.zeros_like(initial)
        v[r] = log[col].to_numpy()
        state[col] = v
    return day, member, code, initial, state, original, trace


def simulate(study, stage, world, code, initial, policy, original, method, *, constrain_goal=None, select_direction=None):
    start = np.where(code, 12+6*((code-1)//3), 120)
    supported = policy["neighbors"] > 0
    picks = initial.copy()
    raw_goals = np.full((len(code),120),np.nan)
    cut, raise_by = GAINS[method]

    def scale(t, obs, log, base, goal):
        raw_goals[:,t] = goal
        valid = supported & (t>=start+3) & (t<start+6)
        gain = np.where(valid,np.where(goal<base,cut,raise_by),1.)
        target = np.where(gain==1.,goal,base+gain*np.clip(goal-base,-pi.LIMIT,pi.LIMIT))
        return target if constrain_goal is None else constrain_goal(t, log, base, target)

    def control(t, obs, log, base, goal, candidate, accepted):
        at45 = (t==start+3)
        picks[at45] = policy["at45"][at45]
        if select_direction is not None:
            rows = np.flatnonzero(at45 & supported & accepted)
            picks[rows] = select_direction(rows, picks[rows], base[rows], candidate[rows])
        action = (t==start) & (candidate<base)
        for slot in (2,3):
            rows = np.flatnonzero(supported & (t==start+slot+2))
            if not len(rows):
                continue
            if method=="half_frozen":
                picks[rows] = original[rows]
                continue
            water = policies.fb.water(obs[rows]).astype(float)
            previous = log[-2][rows,1:].astype(np.float32).astype(float)
            change = water-previous
            signal = (change[:,0],-change[:,1],log[-2][rows,0]-log[-1][rows,0])
            for i,r in enumerate(rows):
                prefix = picks[r] % (1<<slot)
                rule = policy["rule60" if slot==2 else "rule75"][r]
                picks[r] = policies.command(int(policy["parent"][r]),int(prefix),slot,int(rule),
                                             tuple(v[i] for v in signal)).item()
        rows = np.flatnonzero((t>=start+2)&(t<start+6))
        high = (picks[rows] & (1<<(t-start[rows]-2))) != 0
        action[rows] = np.where(high,candidate[rows]>base[rows],candidate[rows]<base[rows])
        return action

    trace,audit = pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,
                              recovery_switch=control,flow_target=scale)
    return picks,trace,audit,raw_goals


def verify(code, state, original, baseline, method, mask, trace, audit, raw_goals):
    time = np.arange(120)[None,:]
    start = np.where(code,12+6*((code-1)//3),120)[:,None]
    slot = time-start-2
    active = time>=start
    window = (slot>=0)&(slot<4)
    altered = window & (slot>=1) & (state["neighbors"][:,None]>0)
    base,target,checked = audit.transpose(2,0,1)
    cut,raise_by = GAINS[method]
    gain = np.where(altered,np.where(raw_goals<base,cut,raise_by),1.)
    recomputed = np.where(gain==1.,raw_goals,base+gain*np.clip(raw_goals-base,-450.,450.))
    np.testing.assert_array_equal(target[active],recomputed[active])
    desired = base+np.clip(target-base,-450.,450.)
    diff = checked-base
    admissible = ((diff>0)&(checked<=desired)) | ((diff<0)&(checked>=desired))
    high = (mask[:,None] & (1<<np.clip(slot,0,3)))!=0
    permitted = ((slot==-2)&(diff<0)) | (window&np.where(high,diff>0,diff<0))
    supply = np.where(admissible&permitted,checked,base)
    np.testing.assert_array_equal(supply[active],trace[:,:,0][active])
    np.testing.assert_array_equal(trace[slot<1],baseline[slot<1])
    np.testing.assert_array_equal(mask%4,original%4)
    np.testing.assert_array_equal(trace[state["neighbors"]==0],baseline[state["neighbors"]==0])
    changed = (trace!=baseline).any(2)
    r = np.flatnonzero(changed.any(1))
    first = changed[r].argmax(1)
    assert altered[r,first].all() and (gain[r,first]<1).all()
    assert (trace[r,first,0]!=baseline[r,first,0]).all()
    if method=="full":
        np.testing.assert_array_equal(trace,baseline)
    if method in ("full","half_frozen"):
        np.testing.assert_array_equal(mask,original)
    else:
        for r0 in np.flatnonzero(state["neighbors"]):
            parent = int(state["parent"][r0])
            assert int(mask[r0]^parent).bit_count()<=2
            for s,rules in ((2,"rule60"),(3,"rule75")):
                k = int(start[r0,0])+s+1
                a,h,o = trace[r0,k-1:k+1].T
                h,o = (v.astype(np.float32).astype(float) for v in (h,o))
                v = h[1]-h[0],o[0]-o[1],a[0]-a[1]
                actual = allowed_action(int(state[rules][r0]),v,parent,int(mask[r0])%(1<<s),s)
                assert actual==int(mask[r0])%(2<<s)
    return dict(changed_paths=len(r),changed_masks=int((mask!=original).sum()),
                cuts=int(((supply<base)&altered).sum()),raises=int(((supply>base)&altered).sum()))


def run(root,seed,pilot):
    study=pi.HistoricalStudy(seed,root/PROJECT)
    folder=f"s{seed}"
    metrics,activity=[],[]
    for stage in ("fit","check"):
        for world in pi.WORLDS:
            d,m,c,initial,state,old,trace0=program(root,folder,stage,world)
            with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
                np.testing.assert_array_equal(d,f["day"])
                np.testing.assert_array_equal(m,f["member"])
                neutral=np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
            for method in GAINS:
                dest=study.out/f"{stage}_{world}_{method}.npz"
                if dest.exists():
                    with np.load(dest) as data:
                        for k,v in (("day",d),("member",m),("code",c)):
                            np.testing.assert_array_equal(data[k],v)
                        mask,trace,audit,raw=(data[k] for k in ("mask","trace","audit","raw_goal"))
                else:
                    mask,trace,audit,raw=simulate(study,stage,world,c,initial,state,old,method)
                key=dict(seed=seed,stage=stage,world=world,method=method)
                activity.append(dict(**key,**verify(c,state,old,trace0,method,mask,trace,audit,raw)))
                def measure(x):
                    a,h,o=x.transpose(2,0,1)
                    return np.array([.25*a.sum()/len(x),15*(h>4).sum()/len(x),15*(o>2).sum()/len(x),h.mean()])
                for end in (95,120):
                    base=measure(neutral[:,:end])
                    delta=measure(trace[:,:end])-base
                    pct=-100*delta[0]/base[0]
                    safe=(delta[1:]<=np.array([0.,0.,.05])+1e-9).all()
                    metrics.append(dict(**key,end=end,saving_pct=pct,safe=safe,half=safe and pct>=.5-1e-9,
                                        **dict(zip(("air","nh","do","mean_nh"),delta))))
                late=measure(trace[:,95:])-measure(neutral[:,95:])
                for k,value in zip(("air","nh","do"),late[:3]):
                    np.testing.assert_allclose(metrics[-1][k]-metrics[-2][k],value,atol=1e-8,rtol=0)
                    activity[-1]["overnight_"+k]=value
                if not dest.exists():
                    pi.publish(dest,day=d,member=m,code=c,mask=mask,trace=trace,audit=audit,raw_goal=raw)
            print(seed,stage,world,"five closed-loop traces and guarded actions verified",flush=True)
            if pilot:
                return
    pd.DataFrame(metrics).to_csv(study.out/"metrics.csv",index=False)
    pd.DataFrame(activity).to_csv(study.out/"activity.csv",index=False)


def compare_feedback(root):
    rows=[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in pi.WORLDS:
                dest=root/PROJECT/f"s{seed}"
                name=f"{stage}_{world}_half_"
                with np.load(dest/(name+"both.npz")) as live,np.load(dest/(name+"frozen.npz")) as frozen:
                    for k in ("day","member","code"):
                        np.testing.assert_array_equal(live[k],frozen[k])
                    a,b=live["trace"],frozen["trace"]
                    diff=live["mask"]^frozen["mask"]
                    assert np.isin(diff,[0,4,8,12]).all()
                    start=np.where(live["code"],12+6*((live["code"]-1)//3),120)
                    first=np.where(diff&4,start+4,np.where(diff&8,start+5,120))
                    prefix=np.arange(120)[None,:]<first[:,None]
                    np.testing.assert_array_equal(a[prefix],b[prefix])
                    air=(a[:,:,0]-b[:,:,0])*.25
                    rows.append(dict(seed=seed,stage=stage,world=world,changed60=int(((diff&4)!=0).sum()),
                                     changed75=int(((diff&8)!=0).sum()),paths=int((a!=b).any(axis=(1,2)).sum()),
                                     air_day=air[:,:95].sum(1).mean(),air_total=air.sum(1).mean()))
    pd.DataFrame(rows).to_csv(HERE/"feedback.csv",index=False)


def collect(root):
    compare_feedback(root)
    for name in ("metrics","activity"):
        d=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
        d.to_csv(HERE/f"{name}.csv",index=False)
        if name=="metrics":
            d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            policies.guard.six_conditions(d).to_csv(HERE/"six_conditions.csv",index=False)
            idx=["seed","stage","world","end"]
            cols=["saving_pct","air","nh","do","mean_nh"]
            ref=pd.read_csv(HERE.parent/"e536"/"metrics.csv").query("method=='all'").set_index(idx).sort_index()
            got=d.query("method=='full'").set_index(idx).sort_index()
            assert got.index.equals(ref.index)
            np.testing.assert_allclose(got[cols],ref[cols],atol=1e-8,rtol=0)
            np.testing.assert_array_equal(got.half,ref.half)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    if args.seed is None:
        collect(args.root)
    else:
        run(args.root,args.seed,args.pilot)
