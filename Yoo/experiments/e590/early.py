"""Measure the benefit of adding a guarded decision at the first 30-minute fork."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e589 import evening
from e570 import authority

PROJECT = "e590_early_guarded_programs"
RULES = list(product(range(3), range(2), range(2), range(2)))
SETS = {"original":list(range(27)), "fixed":list(range(35)), "expanded":list(range(51)),
        "fixed_only":list(range(27,35)), "simple_only":list(range(27,51))}
# Choose a bit only when at least one legal completion remains.
NEXT = np.full((4,16,8,2), -1, int)
for slot in range(4):
    for parent in range(15):
        for pre in range(1 << slot):
            valid = [m for m in range(15) if m%(1 << slot)==pre and (m^parent).bit_count()<=2]
            for bit in range(2):
                if valid:
                    choose = bit if any((m>>slot)&1==bit for m in valid) else 1-bit
                    NEXT[slot,parent,pre,bit] = pre+(choose << slot)


def route(actions, rows, parent, rule):
    parent = np.broadcast_to(np.asarray(parent), rows.shape)
    prefix = np.zeros_like(rows)
    for j, mode in enumerate(rule):
        node = (1<<j)-1+prefix
        low, high, base = actions[node,rows][:,[0,1,4]].T
        assert ((base==low)|(base==high)).all()
        default = (parent>>j)&1
        if j==0:
            bit = default if mode==0 else np.where(low==high, default, mode-1)
        else:
            bit = np.where(low==high,default,(base==low) if mode else (base==high))
        prefix = NEXT[j,parent,prefix,bit.astype(int)]
        assert (prefix>=0).all()
    return prefix


def live(study, world, dates, code, parent, rule, chooser=None):
    rules=np.broadcast_to(np.asarray(rule),(len(code),4)).copy()
    start=np.where(code,12+6*((code-1)//3),200)
    picks=np.zeros(len(code),int)
    def switch(t,obs,log,base,goal,candidate,accepted):
        selected=(t==start)&(candidate<base)
        at30=np.flatnonzero(t==start+2)
        if chooser is not None and len(at30):
            rules[at30]=chooser(t,obs,log,base,candidate,accepted,at30)
        for j in range(4):
            rows=np.flatnonzero(t==start+2+j)
            for r in rows:
                mode=rules[r,j]
                default=(int(parent[r])>>j)&1
                desired=default
                if accepted[r] and candidate[r]!=base[r]:
                    if j==0 and mode:
                        desired=mode-1
                    elif j:
                        desired=int((candidate[r]>base[r])==bool(mode))
                picks[r]=authority.dose.allowed_action(desired,(),int(parent[r]),int(picks[r]),j)
                selected[r]=candidate[r]>base[r] if picks[r]&(1<<j) else candidate[r]<base[r]
        return selected
    return authority.dose.pi.simulate(study,world,dates,code,"both",initial_pulse=False,recovery_switch=switch)[0]


def expanded_case(root,seed,stage,world,pilot=False):
    day,member,old,paths,off=evening.extend.load(root,seed,stage,world)
    with np.load(root/"e496_cross_policy_costs"/f"s{seed}"/f"{stage}_{world}_close.npz") as f:
        parent=f["mask"]
        np.testing.assert_array_equal(f["day"], day)
        np.testing.assert_array_equal(f["member"], member)
    with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
        actions,code=f["actions"],f["code"]
    rows=np.flatnonzero(code)
    rr=np.arange(len(day))
    t=14+6*((code[rows]-1)//3)
    assert (parent[rows]<15).all()
    for r,start in zip(rows,t):
        assert (paths[:,r,:start]==paths[0,r,:start]).all()
    routes=np.tile(parent,(len(RULES),1))
    for i,rule in enumerate(RULES):
        m=route(actions,rows,parent[rows],rule)
        routes[i,rows]=m
        assert all((int(p)^int(k)).bit_count()<=2 and int(k).bit_count()<=3 for p,k in zip(parent[rows],m))
        if rule[0]==0:
            assert (m%2==parent[rows]%2).all()
            assert (paths[old[:,rows],rows,t,0]==paths[m,rows,t,0]).all()
        if pilot and i==19:
            study=authority.dose.pi.HistoricalStudy(seed,root/PROJECT)
            np.testing.assert_array_equal(live(study,world,study.dates[stage],code,parent,rule), paths[routes[i],rr,:120])
    return day,member,np.vstack((old,routes)),paths,off


def run(root,seed,pilot):
    ref=pd.read_csv(evening.HERE/"bounds.csv").query("seed==@seed").set_index(["stage","mode"])
    logs,metrics,choices=[],[],[]
    for stage in ("fit","check"):
        cases=[expanded_case(root,seed,stage,w,pilot) for w in authority.dose.pi.WORLDS]
        day,member=cases[0][:2]
        for i in (0,1):
            np.testing.assert_array_equal(cases[0][i],cases[1][i])
        for horizon in ("original","long"):
            table=np.concatenate([evening.effects(c,horizon) for c in cases],axis=2)
            scores={}
            for name,labels in SETS.items():
                allowed=np.zeros(table.shape[:2],bool)
                allowed[:,labels]=True
                ids,best=evening.period.optimize(table,allowed)
                scores[name]=best
                key=dict(seed=seed,stage=stage,horizon=horizon,scope=name)
                logs.append(dict(**key,water=ids is not None,half=best>=.5-1e-8,saving=best if ids is not None else np.nan))
                if name=="original":
                    known=ref.loc[stage,horizon]
                    assert known.water==(ids is not None)
                    if ids is not None:
                        np.testing.assert_allclose(best,known.saving,atol=2e-7,rtol=0)
                if ids is not None:
                    rec=evening.audit(cases,ids,horizon,key)
                    np.testing.assert_allclose(min(v["saving"] for v in rec),best,atol=2e-7,rtol=0)
                    assert all(v["water"] for v in rec)
                    metrics.extend(rec)
                    choices.extend(dict(**key,day=d,member=m,program=i) for d,m,i in zip(day,member,ids))
            assert scores["original"]<=scores["fixed"]+2e-7 and scores["fixed"]<=scores["expanded"]+2e-7
            assert scores["fixed_only"]<=scores["simple_only"]+2e-7 and scores["simple_only"]<=scores["expanded"]+2e-7
        if pilot:
            return
    out=root/PROJECT/f"s{seed}"
    out.mkdir(exist_ok=True,parents=True)
    for name,records in (("bounds",logs),("metrics",metrics),("choices",choices)):
        pd.DataFrame(records).to_csv(out/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("bounds","metrics","choices"):
            pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv",float_precision="round_trip") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
