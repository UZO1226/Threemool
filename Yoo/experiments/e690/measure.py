"""Measure fixed controllers, date-common calendars, and perfect individual 30-minute decisions."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds,LinearConstraint,milp

from paired_supply import HERE,PROJECT,ENDS,FIELDS,LIMIT,physical
from sensor_tables import SCALE


def costs(trace,neutral):
    actual = np.stack([physical(trace,end) for end in ENDS],axis=-2)
    base = np.stack([physical(neutral,end) for end in ENDS],axis=1)
    delta = actual-base
    delta[...,0] *= 100/base[...,0].mean(axis=0)
    return delta


def one_world(values,air_only):
    n = values.shape[1]
    normalized = ((values-LIMIT)/SCALE).reshape(2,n,8)
    if air_only:
        normalized = normalized[:,:,[0,4]]
    lo,hi = normalized/n
    rhs = -lo.sum(axis=0)
    result = milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(0,1),
                  constraints=LinearConstraint((hi-lo).T,-np.inf,rhs+1e-10),
                  options={"mip_rel_gap":0,"presolve":True})
    if result.status==2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    pick = result.x.round().astype(int)
    assert (normalized[pick,np.arange(n)].mean(axis=0)<=1e-8).all()
    return pick


def calendars(v,day):
    days = np.unique(day)
    low = v[:,0].mean(axis=1)
    changes = np.stack([(v[:,1,day==d]-v[:,0,day==d]).sum(axis=1)/len(day) for d in days])
    used = np.flatnonzero(np.any(changes!=0,axis=(1,2,3)))
    plans = np.zeros((2**len(used),len(days)),int)
    plans[:,used] = np.array(list(product((0,1),repeat=len(used)))).reshape(len(plans),len(used))
    outcomes = low+np.einsum("pd,dwhk->pwhk",plans,changes)
    water = (outcomes[...,1:]<=LIMIT[1:]+1e-9).all(axis=(1,2,3))
    worst_saving = -outcomes[...,0].max(axis=(1,2))
    best = int(np.where(water,worst_saving,-np.inf).argmax()) if water.any() else None
    best_air = int(worst_saving.argmax())
    return days,plans,water,worst_saving,best,best_air


def run(root,seeds,stages,save):
    records,counts,certs,flows = [],[],[],[]
    original = pd.read_csv(HERE.parent/"e688/metrics.csv").query("mode=='four' and control=='policy'").set_index(
        ["seed","stage","world","end"])
    for seed,stage in product(seeds,stages):
        blocks = []
        for world in ("raw","refit"):
            with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
                day,member,t,code,paths,off = (f[k] for k in ("day","member","t","code","paths","off"))
                rr = np.arange(len(day))
                if blocks:
                    np.testing.assert_array_equal(day,reference_days)
                    np.testing.assert_array_equal(member,reference_members)
                reference_days,reference_members = day,member
                original_wide = paths[f["first"].astype(int),rr]
                cell = dict(seed=seed,stage=stage,world=world)
                for mode,trace in (("original",f["old"]),("original_wide",original_wide),
                                   ("low",paths[0]),("high",paths[1])):
                    mean = costs(trace,off).mean(axis=0)
                    for end,delta in zip(ENDS,mean):
                        if mode=="original":
                            old = original.loc[seed,stage,world,end]
                            np.testing.assert_allclose(delta,np.r_[-old.saving,old[FIELDS[1:]].to_numpy(float)],
                                                       rtol=0,atol=1e-8)
                        records.append(cell|dict(mode=mode,end=end,saving=-delta[0],nh=delta[1],
                            do=delta[2],mean_nh=delta[3],passed=bool((delta<=LIMIT+1e-9).all())))
                values = costs(paths,off)
                blocks.append(values)
                metric = (paths[1,:,:,0]-paths[0,:,:,0])*.25
                changed = metric[rr,t]!=0
                assert not np.any(changed & f["cold"])
                flips = (metric[:,:95].sum(axis=1)<-1e-8)&(metric.sum(axis=1)>1e-8)
                for i in rr:
                    flows.append(cell|dict(day=day[i],member=member[i],active=bool(code[i]),cold=f["cold"][i],
                        changed=changed[i],at30_m3=metric[i,t[i]],day_m3=metric[i,:95].sum(),
                        overnight_m3=metric[i,95:].sum(),total_m3=metric[i].sum(),reversed=flips[i]))
        values = np.stack(blocks)
        days,plans,water,savings,best,air = calendars(values,day)
        chosen = {"date_air":air,"date_quality":best}
        info = dict(seed=seed,stage=stage)
        counts.append(info|dict(scope="date",calendars=len(plans),water=int(water.sum()),air=savings[air]>=.5-1e-9,
            all=best is not None and savings[best]>=.5-1e-9,best_air=savings[air],
            safe_air=savings[best] if best is not None else np.nan))
        for j,world in enumerate(("raw","refit")):
            for label,ind in chosen.items():
                if ind is None:
                    continue
                assignment = plans[ind,np.searchsorted(days,day)]
                raw = values[j,assignment,np.arange(len(day))].mean(axis=0)
                np.testing.assert_allclose(savings[ind],-max(values[k,assignment,np.arange(len(day))].mean(axis=0)[:,0].max()
                                                            for k in range(2)),atol=1e-9)
                if label=="date_quality":
                    assert (raw[:,1:]<=LIMIT[1:]+1e-9).all()
                certs.append(pd.DataFrame(dict(day=day,member=member,high=assignment,world=world,kind=label,**info)))
            flexible = {}
            for label in ("air","all"):
                pick = one_world(values[j],label=="air")
                flexible[label] = pick is not None
                if pick is not None:
                    certs.append(pd.DataFrame(dict(day=day,member=member,high=pick,world=world,kind=label,**info)))
            counts.append(info|dict(scope=world,**flexible))
    bounds = pd.DataFrame(counts)
    print(bounds[["seed","stage","scope","air","all","safe_air"]].to_string(index=False))
    if save:
        for name,tab in (("metrics",pd.DataFrame(records)),("bounds",bounds),
                         ("witness",pd.concat(certs)),("flow_pairs",pd.DataFrame(flows))):
            tab.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    run(args.root,[11] if args.pilot else range(10,15),["fit"] if args.pilot else ["fit","check"],not args.pilot)
