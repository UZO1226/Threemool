"""Transfer schedule costs from controllers with similar actions on shared past observations."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e484"))
import lookahead
from head import park, measured_inputs

model,effect,direct=lookahead.model,lookahead.effect,lookahead.direct
PROJECT="e496_cross_policy_costs"
METHODS=("self","all","close","distant")
SEEDS=tuple(range(10,15))
PROBE_TIMES=(12,36,60,84)


class Transfer:
    def __init__(self,root,seed,study):
        self.root=root
        self.seed=seed
        self.study=study
        self.inlet=lookahead.Inlet(root)
        self.ranks={}
        self.audit=[]
        self.donors=[s for s in SEEDS if s!=seed]
        self.banks=[]
        self.agents={seed:study.agent}
        self.library=None
        for s in self.donors:
            cfg=park.choices
            agent=cfg.trial.factory("fcsrl",s,study.prep,cfg.base.common.config(66))
            agent.load(study.checkpoint.parent.parent/f"seed_{s}"/"model_final")
            self.agents[s]=agent
            for world in direct.WORLDS:
                case=effect.planner.expanded.load(root,s,world)
                days=np.unique(case.day.astype("datetime64[D]"))
                if self.library is None:
                    self.library=days
                else:
                    np.testing.assert_array_equal(self.library,days)
                self.banks.append(model.build(case))

    def rank(self,stage,day):
        key=stage,day
        if key not in self.ranks:
            eval_days=np.array(self.study.dates[stage],dtype="datetime64[D]")
            excluded=np.unique(np.r_[eval_days-1,eval_days,eval_days+1])
            dates=self.library[(self.library+1<day)&~np.isin(self.library,excluded)][-5:]
            probe_count=len(dates)*len(PROBE_TIMES)
            if probe_count:
                observed=np.concatenate([measured_inputs(self.study.days,[str(d)])[list(PROBE_TIMES)] for d in dates])
                actions={s:self.agents[s].act_det(observed) for s in SEEDS}
                flows={s:lookahead.terminal.pi.old.action_to_air(a[:,0]) for s,a in actions.items()}
                distances={s:np.abs(flows[s]-flows[self.seed]).mean() for s in SEEDS}
                assert distances[self.seed]==0
                for s in self.donors:
                    expected=sum(abs(float(u)-float(v)) for u,v in zip(flows[s],flows[self.seed]))/probe_count
                    np.testing.assert_allclose(distances[s],expected,rtol=1e-7,atol=1e-7)
            else:
                distances={s:0. for s in self.donors}
            order=sorted(self.donors,key=lambda s:(distances[s],s))
            self.ranks[key]=(order,probe_count)
            for i,s in enumerate(order):
                self.audit.append(dict(seed=self.seed,stage=stage,day=str(day),donor=s,rank=i+1,probes=probe_count,
                                       first_day=str(dates[0]) if probe_count else "",last_day=str(dates[-1]) if probe_count else "",
                                       distance_m3h=distances[s],tie=(list(distances[j] for j in self.donors).count(distances[s])>1)))
        return self.ranks[key]

    def live(self,study,case,stage,world,dyn,target_banks,method,selector):
        if method=="self":
            result=model.live(study,case,stage,world,dyn,target_banks,"anchored",selector=effect.select,
                              forecast_input=self.inlet)
            with np.load(self.root/lookahead.PROJECT/study.out.name/f"{stage}_{world}_quarter_hour.npz") as ref:
                for k,v in (("day",case.day),("member",case.member),("mask",result[0]),("trace",result[1])):
                    np.testing.assert_array_equal(ref[k],v)
            return result
        def select(banks,eligible,query,immediate,method,decision_date):
            order,probes=self.rank(stage,decision_date)
            if not probes or not all(len(rows) for rows in eligible):
                return 0,None
            take={"all":order,"close":order[:2],"distant":order[-2:]}[method]
            physical=[]
            projected=[]
            for s in take:
                offset=self.donors.index(s)*2
                estimates,scores=[],[]
                for wi in range(2):
                    k=offset+wi
                    delta,volume=effect.estimate(banks[k],eligible[k],query,immediate,"anchored")
                    estimates.append(delta)
                    scaled=delta.copy()
                    scaled[...,0]*=100/volume
                    scores.append((scaled-effect.stable.LIMIT)/effect.stable.UNIT)
                physical.append(estimates)
                projected.append(scores)
            avg=np.mean(projected,axis=0)
            _,(idx,)=direct.best_index(np.concatenate(avg,axis=1))
            return int(direct.IDS[idx]),np.mean(physical,axis=0)
        return model.live(study,case,stage,world,dyn,self.banks,method,selector=select,
                          forecast_input=self.inlet,pass_decision_date=True)


def collect(root):
    for name in ("metrics","donors"):
        d=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv") for s in SEEDS],ignore_index=True)
        d.to_csv(HERE/f"{name}.csv",index=False)
        if name=="metrics":
            d[d.endpoint.isin(["day","carry"])].groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    spec=importlib.util.spec_from_file_location("physical_audit",HERE.parent/"e449"/"verify.py")
    audit=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    audit.check(root,HERE,PROJECT,METHODS)
    comparisons=[]
    for seed in SEEDS:
        for stage in ("fit","check"):
            for world in direct.WORLDS:
                name=f"{stage}_{world}"
                source=root/PROJECT/f"s{seed}"
                with np.load(source/f"{name}_close.npz") as near:
                    chosen,trace=near["mask"],near["trace"]
                for method in ("distant","all","self"):
                    with np.load(source/f"{name}_{method}.npz") as alternate:
                        different=alternate["mask"]!=chosen
                        physical=np.any(alternate["trace"]!=trace,axis=(1,2))
                    assert np.all(~physical|different)
                    comparisons.append(dict(seed=seed,stage=stage,world=world,against=method,
                                            masks=int(different.sum()),paths=int(physical.sum())))
    pd.DataFrame(comparisons).to_csv(HERE/"choices.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        collect(a.root)
    else:
        study=lookahead.terminal.pi.HistoricalStudy(a.seed,a.root/PROJECT)
        policy=Transfer(a.root,a.seed,study)
        lookahead.terminal.shrink.run(a.root,a.seed,a.smoke,build=model.build,project_name=PROJECT,study=study,
                                      methods=METHODS,live=policy.live)
        if not a.smoke:
            pd.DataFrame(policy.audit).to_csv(study.out/"donors.csv",index=False)
