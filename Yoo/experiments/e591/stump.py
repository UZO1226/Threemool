"""Fit a two-leaf controller to completed days before the 30-minute decision."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e590 import early
from e574 import learn as tree

PROJECT="e591_early_program_stump"
METHODS=("fixed_constant","fixed_tree","free_constant","free_tree")


def features(path, rows, t, actions):
    now=path[rows,t-1,1:].astype(np.float32).astype(float)
    before=path[rows,t-3,1:].astype(np.float32).astype(float)
    volume=.25*(path[rows,t-1,0]+path[rows,t-2,0])
    low,high,base=actions[0,rows][:,[0,1,4]].T
    return np.column_stack((now,now-before,volume,(high-base)+(low-base)))


class History(tree.past.Archive):
    def __init__(self, root, seed, world):
        super().__init__(root,seed,world)
        self.early_x=features(self.paths[0],self.rows,self.step-1,self.actions)

    @lru_cache(maxsize=16)
    def program_cost(self,parent):
        masks=np.stack([early.route(self.actions,self.rows,parent,rule) for rule in early.RULES])
        return self.delta[masks,self.rows].swapaxes(0,1)

    def sample(self, date, blocked, parent):
        rows=self.rows[(self.day+1<date)&~np.isin(self.day,blocked)]
        if not len(rows):
            return None
        dates, inv, count=np.unique(self.day[rows],return_inverse=True,return_counts=True)
        weights=1/(len(dates)*count[inv])
        volume=(weights[:,None]*self.off[rows,:,0]).sum(0)
        cost=self.program_cost(parent)[rows].copy()
        cost[...,0]*=100/volume
        return self.day[rows],self.early_x[rows],((cost-tree.LIMIT)/tree.SCALE)*weights[:,None,None,None]


def score(trace,neutral,method,keys,ends=(95,120,191)):
    for end in ends:
        off=early.evening.extend.integrate(neutral,end)
        diff=early.evening.extend.integrate(trace,end)-off
        saving=-100*diff[0]/off[0]
        water=(diff[1:]<=np.array([0.,0.,.05])+1e-9).all()
        yield dict(**keys,method=method,end=end,saving=saving,water=water,half=water and saving>=.5-1e-9,
                   **dict(zip(("air","nh","do","mean_nh"),diff)))


def shuffle(routes, paths, neutral, selected, day, active, keys):
    rows=np.arange(len(day))
    for end in (95,120,191):
        phys=early.authority.budget.physical(paths[:,:,:end])
        current=phys[routes[selected,rows],rows].copy()
        for date in np.unique(day[active]):
            g=active[day[active]==date]
            current[g]=phys[routes[selected[g,None],g],g].mean(0)
        off=early.evening.extend.integrate(neutral,end)
        d=current.mean(0)-off
        gain=-100*d[0]/off[0]
        safe=(d[1:]<=np.array([0.,0.,.05])+1e-9).all()
        yield dict(**keys,method="shuffle",end=end,saving=gain,water=safe,half=safe and gain>=.5-1e-9,
                   **dict(zip(("air","nh","do","mean_nh"),d)))


def run(root,seed,pilot):
    archives=[History(root,seed,w) for w in tree.dose.pi.WORLDS]
    study=tree.dose.pi.HistoricalStudy(seed,root/PROJECT)
    metrics,logs=[],[]
    for stage in ("fit","check"):
        dates=np.array(study.dates[stage],dtype="datetime64[D]")
        blocked=np.unique(np.r_[dates-1,dates,dates+1])
        @lru_cache(maxsize=None)
        def train(date,parent):
            samples=[h.sample(date,blocked,parent) for h in archives]
            results={}
            for size,kind in ((8,"fixed"),(24,"free")):
                sub=[None if sample is None else (sample[0],sample[1],sample[2][:,:size])
                     for sample in samples]
                rule=tree.learn(sub,order=np.arange(size))
                results[kind+"_constant"]=rule["constant"]
                results[kind+"_tree"]=rule["joint"]
            used=[] if samples[0] is None else np.unique(samples[0][0])
            assert all(d+1<date and d not in blocked for d in used)
            return results,len(used),str(max(used)) if len(used) else ""
        for world in tree.dose.pi.WORLDS:
            day,member,routes,paths,neutral=early.expanded_case(root,seed,stage,world)
            routes=routes[27:]
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
                code,actions=f["code"],f["actions"]
            with np.load(root/"e496_cross_policy_costs"/f"s{seed}"/f"{stage}_{world}_close.npz") as f:
                parent=f["mask"]
            active=np.flatnonzero(code)
            t=14+6*((code[active]-1)//3)
            x=features(paths[0],active,t,actions)
            lookup={r:i for i,r in enumerate(active)}
            keys=dict(seed=seed,stage=stage,world=world)
            labels={m:np.zeros(len(day),int) for m in METHODS}
            for r,observed in zip(active,x):
                rules,count,latest=train(np.datetime64(day[r],"D"),int(parent[r]))
                for m,rule in rules.items():
                    k=int(rule.predict(observed[None])[0])
                    labels[m][r]=k
                    logs.append(dict(**keys,method=m,day=day[r],member=member[r],parent=parent[r],days=count,
                                     latest=latest,field=rule.col,threshold=rule.threshold,left=rule.low,
                                     right=rule.high,program=k,**dict(zip(tree.FEATURES,observed))))
            rr=np.arange(len(day))
            for m,ids in labels.items():
                path=paths[routes[ids,rr],rr]
                if seed==10 and stage=="fit" and world=="raw" and m=="free_tree":
                    def choose(step,obs,log,base,candidate,accepted,rows):
                        now=tree.dose.policies.fb.water(obs[rows]).astype(float)
                        before=log[-3][rows,1:].astype(np.float32).astype(float)
                        vol=.25*(log[-2][rows,0]+log[-1][rows,0])
                        gap=np.where(accepted[rows],candidate[rows]-base[rows],0.)
                        live_x=np.column_stack((now,now-before,vol,gap))
                        np.testing.assert_allclose(live_x,x[[lookup[r] for r in rows]],atol=1e-8,rtol=0)
                        picks=[int(train(np.datetime64(day[r],"D"),int(parent[r]))[0][m].predict(v[None])[0]) for r,v in zip(rows,live_x)]
                        np.testing.assert_array_equal(picks,ids[rows])
                        return np.asarray(early.RULES)[picks]
                    direct=early.live(study,world,study.dates[stage],code,parent,early.RULES[0],chooser=choose)
                    np.testing.assert_array_equal(path[:,:120],direct)
                metrics.extend(score(path,neutral,m,keys))
            metrics.extend(shuffle(routes,paths,neutral,labels["free_tree"],day,active,keys))
            if pilot:
                return
    for name,records in (("metrics",metrics),("decisions",logs)):
        pd.DataFrame(records).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed,a.pilot)
    else:
        for name in ("metrics","decisions"):
            pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv",float_precision="round_trip") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
