"""Learn and execute daily load-conditional policies for two treatment-plant models."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
from allocation import METHODS, allocate, boundaries
sys.path.insert(0,str(HERE.parent/"e478"))
import available

daily, base = available.daily, available.base
PROJECT = "e479_load_regret"


class Decision:
    def __init__(self, study, reader, day, cuts, rule):
        self.record = study.days[str(day)]
        self.reader = reader
        self.cuts = cuts
        self.rule = rule

    def predict(self, obs):
        step = int(obs[0,0])
        np.testing.assert_array_equal(obs[0,1:],daily.readings(self.record,step)[1:3])
        vector = self.reader(step)
        group = np.searchsorted(self.cuts,vector[1]*vector[2],side="right")
        return np.array([base.direct.IDS[self.rule[group]]])


class Regret(available.AsOf):
    def __init__(self, study, root, smoke):
        super().__init__(study,root,smoke)
        self.plans = {}
        self.fits = []

    def learn(self, banks, keep, stage, day):
        h = banks[0].history
        np.testing.assert_array_equal(h.day,banks[1].history.day)
        np.testing.assert_array_equal(h.active,banks[1].history.active)
        active = h.active[keep]
        dates = h.day[keep]
        loads = banks[0].daily[keep,1]*banks[0].daily[keep,2]
        np.testing.assert_array_equal(loads,banks[1].daily[keep,1]*banks[1].daily[keep,2])
        unique, first = np.unique(dates[active],return_index=True)
        stats = {}
        if len(unique)<2:
            cuts = np.array([])
            policies = {m:np.zeros(1,int) for m in METHODS}
        else:
            cuts = boundaries(loads[active][first])
            groups = np.searchsorted(cuts, loads, side="right")
            groups[~active] = 0
            deltas = [b.history.delta[keep] for b in banks]
            for d in deltas:
                assert (d[~active]==0).all()
            policies,stats = allocate(groups,deltas,[b.history.neutral[keep] for b in banks])
        models = {}
        for m in METHODS:
            self.fits.append(dict(stage=stage,day=str(day),method=m,active_days=len(unique),n_days=len(np.unique(dates)),
                                  last_day=str(dates.max()) if len(dates) else "",
                                  cuts=" ".join(map(str,cuts)),rule=" ".join(map(str,base.direct.IDS[policies[m]])),**stats))
            models[m] = Decision(self.study,self.reader(day),day,cuts,policies[m])
        return models

    def live(self,study,case,stage,world,dyn,banks,method,selector):
        dates = case.day.astype("datetime64[D]")
        days = np.unique(dates)
        banned = np.unique(np.r_[days-1,days,days+1])
        history = banks[0].history.day
        if stage not in self.plans:
            self.plans[stage] = {d:self.learn(banks,np.flatnonzero((history+1<d)&~np.isin(history,banned)),stage,d)
                                 for d in days}
        def measured(t,obs,x):
            return np.column_stack((np.full(len(obs),t),obs[:,5],obs[:,9]))
        ids,trace = base.direct.live(study,case,stage,world,self.plans[stage],method,measured)
        for d in days:
            assert len(np.unique(ids[dates==d]))==1
        return ids,trace,None,[]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        for name in ("metrics","rules"):
            parts=[]
            for seed in range(10,15):
                part=pd.read_csv(a.root/PROJECT/f"s{seed}"/f"{name}.csv")
                if "seed" in part:
                    assert (part.seed==seed).all()
                parts.append(part.assign(seed=seed))
            table=pd.concat(parts,ignore_index=True)
            table.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                table.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(
                    HERE/"by_seed.csv")
    else:
        study=base.planner.prior.pi.HistoricalStudy(a.seed,a.root/PROJECT)
        policy=Regret(study,a.root,a.smoke)
        base.shrink.run(a.root,a.seed,a.smoke,build=policy.build,project_name=PROJECT,methods=METHODS,
                        audit_baseline=True,live=policy.live,study=study)
        if not a.smoke:
            pd.DataFrame(policy.fits).to_csv(study.out/"rules.csv",index=False)
