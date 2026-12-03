"""Replay the daily policy with the latest timestamped influent concentration at both lags."""
import argparse
from functools import lru_cache, partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e473"))
import daily
sys.path.insert(0,str(HERE.parent/"e372"))
from load_control import Influent, RAW

base = daily.base
PROJECT = "e478_asof_influent"


class AsOf(daily.DailyPolicy):
    def __init__(self, study, root, smoke):
        super().__init__(study,smoke)
        self.inflow = Influent(root,RAW)
        self.times = self.inflow.readings.Time.to_numpy(float)
        self.concs = self.inflow.readings.S_NH.to_numpy(float)
        self.audit = {}

    def reader(self,day):
        return partial(self.vector,str(day))

    @lru_cache(maxsize=None)
    def vector(self,day,step):
        first = self.inflow.flow.index.get_loc(pd.Timestamp(day)+pd.Timedelta(minutes=12))
        ix = first+np.array([step-2,step])
        clock = self.inflow.dt[ix]
        pos = np.searchsorted(self.times,clock,side="right")-1
        assert (pos>=0).all() and (pos+1<len(self.times)).all()
        assert (self.times[pos]<=clock).all() and (clock<self.times[pos+1]).all()
        q = self.inflow.flow.to_numpy()[ix]
        checked = np.interp(clock,self.times,self.concs)
        aligned = (np.column_stack((q,checked))/[1000.,50.]).astype(np.float32).astype(float)
        record = daily.readings(self.study.days[day],step)
        np.testing.assert_allclose(np.r_[step,aligned[1],aligned[1]-aligned[0]],record,rtol=0,atol=2e-7)
        pair = (np.column_stack((q,self.concs[pos]))/[1000.,50.]).astype(np.float32).astype(float)
        self.audit[day,step] = dict(day=day,step=step,
                                    previous_age_min=(clock[0]-self.times[pos[0]])*1440,
                                    current_age_min=(clock[1]-self.times[pos[1]])*1440,
                                    next_after_min=(self.times[pos[1]+1]-clock[1])*1440,
                                    old_previous=checked[0],old_current=checked[1],
                                    previous=self.concs[pos[0]],current=self.concs[pos[1]])
        return np.r_[step,pair[1],pair[1]-pair[0]]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        base.report(a.root,PROJECT,HERE,tuple(daily.WIDTH))
    else:
        study=base.planner.prior.pi.HistoricalStudy(a.seed,a.root/PROJECT)
        policy=AsOf(study,a.root,a.smoke)
        base.shrink.run(a.root,a.seed,a.smoke,build=policy.build,project_name=PROJECT,methods=tuple(daily.WIDTH),
                        audit_baseline=True,live=policy.live,study=study)
        if not a.smoke:
            pd.DataFrame(policy.audit.values()).to_csv(study.out/"readings.csv",index=False)
