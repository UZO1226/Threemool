"""Select downstream guarded corrections after observing the first delivered flow."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e593 import gate

stump,tree = gate.stump,gate.tree
early = stump.early
PROJECT = "e595_postdelivery_tail"
METHODS = ("keep","constant","before","after")


def fixed_first(raw, parent, old, correction):
    program,high,x = gate.directions(raw,parent,old)
    change = (raw[:,5]!=0) & correction.predict(x).astype(bool)
    return np.where(change,8*(2-high)+program%8,program)


def options(program):
    return np.column_stack((program,*[8*(program//8)+j for j in range(8)]))


def observed(paths,actions,rows,step,prefix):
    now = paths[prefix,rows,step-1,1:].astype(np.float32).astype(float)
    last = paths[prefix,rows,step-2,1:].astype(np.float32).astype(float)
    volume = .25*paths[prefix,rows,step-1,0]
    return np.column_stack((now,now-last,volume,actions))


def flow_gap(actions):
    return (actions[:,1]-actions[:,4])+(actions[:,0]-actions[:,4])


def design(histories,date,blocked,parent,old):
    _,correction,_ = gate.fit(histories,date,blocked,parent,old)
    data = {"before":[],"after":[]}
    for h in histories:
        rows = h.rows[(h.day+1<gate.monday(date)) & ~np.isin(h.day,blocked)]
        if not len(rows):
            return correction, {m:gate.KEEP for m in METHODS}
        days = h.day[rows]
        distinct,inv,counts = np.unique(days,return_inverse=True,return_counts=True)
        weights = 1/(len(distinct)*counts[inv])
        program = fixed_first(h.early_x[rows],parent,old,correction)
        ids = options(program)
        bits = np.where(program<8,parent%2,np.where(h.early_x[rows,5]!=0,program>=16,parent%2)).astype(int)
        zero = np.zeros(len(rows),int)
        before = observed(h.paths,flow_gap(h.actions[0,rows]),rows,h.step[rows]-1,zero)
        after = observed(h.paths,flow_gap(h.actions[1+bits,rows]),rows,h.step[rows],bits)
        cost = h.program_cost(parent)[rows[:,None],ids].copy()
        volume = (weights[:,None]*h.off[rows,:,0]).sum(0)
        cost[...,0] *= 100/volume
        targets = ((cost-tree.LIMIT)/tree.SCALE)*weights[:,None,None,None]
        data["before"].append((days,before,targets))
        data["after"].append((days,after,targets))
    before,after = (tree.learn(data[key],order=np.arange(9)) for key in ("before","after"))
    assert before["constant"]==after["constant"]
    return correction,dict(keep=gate.KEEP,constant=before["constant"],before=before["joint"],after=after["joint"])


def replay(study,stage,world,code,parent,programs,rules,expected):
    dates = study.dates[stage]
    start = np.where(code,12+6*((code-1)//3),200)
    mask = np.zeros(len(code),int)
    chosen = programs.copy()
    def switch(t,obs,log,base,goal,candidate,accepted):
        selected = (t==start)&(candidate<base)
        for j in range(4):
            rows = np.flatnonzero(t==start+2+j)
            if j==1 and len(rows):
                now = tree.dose.policies.fb.water(obs[rows]).astype(float)
                last = log[-2][rows,1:].astype(np.float32).astype(float)
                gap = np.where(accepted[rows],candidate[rows]-base[rows],0.)
                x = np.column_stack((now,now-last,.25*log[-1][rows,0],gap))
                np.testing.assert_allclose(x,expected[rows],atol=1e-8,rtol=0)
                ids = [int(rules[r].predict(v[None])[0]) for r,v in zip(rows,x)]
                chosen[rows] = options(programs[rows])[np.arange(len(rows)),ids]
            for r in rows:
                mode = early.RULES[chosen[r]][j]
                bit = (int(parent[r])>>j)&1
                if accepted[r] and candidate[r]!=base[r]:
                    if j==0 and mode:
                        bit = mode-1
                    elif j:
                        bit = int((candidate[r]>base[r])==bool(mode))
                mask[r] = early.authority.dose.allowed_action(bit,(),int(parent[r]),int(mask[r]),j)
                selected[r] = candidate[r]>base[r] if mask[r]&(1<<j) else candidate[r]<base[r]
        return selected
    return tree.dose.pi.simulate(study,world,dates,code,"both",initial_pulse=False,recovery_switch=switch)[0]


def run(root,seed,pilot):
    study = tree.dose.pi.HistoricalStudy(seed,root/PROJECT)
    histories = [stump.History(root,seed,w) for w in tree.dose.pi.WORLDS]
    def read(folder, file):
        data = pd.read_csv(folder/file,float_precision="round_trip")
        return data[data.seed==seed]
    base = read(stump.HERE,"decisions.csv").query("method=='free_tree'")
    changes = read(gate.HERE,"decisions.csv")
    previous = read(gate.HERE,"metrics.csv").query("method=='sensor'")
    logs,results = [],[]
    for stage in ("fit","check"):
        dates = np.array(study.dates[stage],dtype="datetime64[D]")
        blocked = np.unique(np.r_[dates-1,dates,dates+1])
        @lru_cache(maxsize=None)
        def train(date,parent,old):
            return design(histories,date,blocked,parent,old)
        for world in tree.dose.pi.WORLDS:
            day,member,routes,paths,off = early.expanded_case(root,seed,stage,world)
            routes = routes[27:]
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
                code,actions = f["code"],f["actions"]
            with np.load(root/"e496_cross_policy_costs"/f"s{seed}"/f"{stage}_{world}_close.npz") as f:
                parent = f["mask"]
            key = dict(seed=seed,stage=stage,world=world)
            older = base.query("stage==@stage and world==@world").set_index(["day","member"])
            flipped = changes.query("stage==@stage and world==@world").set_index(["day","member"])
            active = np.flatnonzero(code)
            rr = np.arange(len(day))
            programs = np.zeros(len(day),int)
            policies = {}
            for r in active:
                idx = (day[r],member[r])
                row = older.loc[idx]
                old = tree.Rule(int(row.field),row.threshold,int(row.left),int(row.right))
                correction,policies[r] = train(np.datetime64(day[r],"D"),int(parent[r]),old)
                programs[r] = fixed_first(row[list(tree.FEATURES)].to_numpy(float)[None],parent[r],old,correction)[0]
                saved = int(row.program)
                if idx in flipped.index and flipped.loc[idx,"sensor"]:
                    saved = int(flipped.loc[idx,"alternative"])
                assert saved==programs[r]
            at30 = 14+6*((code[active]-1)//3)
            prefix = routes[programs[active],active]%2
            before = observed(paths,flow_gap(actions[0,active]),active,at30,np.zeros(len(active),int))
            after = observed(paths,flow_gap(actions[1+prefix,active]),active,at30+1,prefix)
            menu = routes[options(programs).T,rr]
            assert (paths[menu[:,active],active,at30,0]==paths[prefix,active,at30,0]).all()
            ids = {}
            for method in METHODS:
                ids[method] = np.zeros(len(day),int)
                for i,r in enumerate(active):
                    rule = policies[r][method]
                    x = before[i] if method=="before" else after[i]
                    k = int(rule.predict(x[None])[0])
                    ids[method][r] = k
                    logs.append(dict(**key,day=day[r],member=member[r],method=method,program=programs[r],
                                     tail=k,field=rule.col,threshold=rule.threshold,left=rule.low,right=rule.high,
                                     **dict(zip(tree.FEATURES,x))))
                trace = paths[menu[ids[method],rr],rr]
                scored = list(stump.score(trace,off,method,key))
                if method=="keep":
                    ref = previous.query("stage==@stage and world==@world").sort_values("end")
                    cols = ["saving","air","nh","do","mean_nh"]
                    np.testing.assert_allclose(pd.DataFrame(scored)[cols],ref[cols],atol=1e-8,rtol=0)
                if method=="after" and (seed,stage,world)==(10,"fit","raw"):
                    expected = np.zeros((len(day),6))
                    expected[active] = after
                    actual = replay(study,stage,world,code,parent,programs,{r:policies[r][method] for r in active},expected)
                    np.testing.assert_array_equal(actual,trace[:,:120])
                results.extend(scored)
            results.extend(stump.shuffle(menu,paths,off,ids["after"],day,active,key))
            if pilot:
                return
    for name,data in (("metrics",results),("decisions",logs)):
        pd.DataFrame(data).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions"):
            pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv",float_precision="round_trip") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
