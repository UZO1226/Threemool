"""Use observed 45-minute flow and water to predict a paired continuation contrast."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e516"))
import option

seq = option.seq
fb = option.fb
METHODS = ("flex","paired","calendar","supply","sensors")
PROJECT = "e518_paired_continuation_contrast"


def differences(events, masks, eligible):
    success = [events[:,eligible[((masks[eligible] >> 1) & 1) == h]].any(1) for h in (0,1)]
    return success[1].astype(int)-success[0].astype(int)


def direction(scores, default):
    regret_low = max(0., max(scores))
    regret_high = max(0., -min(scores))
    if abs(regret_low-regret_high) <= 1e-12:
        return default
    return int(regret_high < regret_low)


def regression(x, y, days):
    _, index, sizes = np.unique(days,return_inverse=True,return_counts=True)
    weight = 1./sizes[index]
    center = np.average(x,axis=0,weights=weight)
    intercept = np.average(y,weights=weight)
    scale = np.sqrt(np.average((x-center)**2,axis=0,weights=weight))
    scale[scale<1e-8] = 1.
    z = (x-center)/scale
    lhs = z.T @ (weight[:,None]*z) + np.eye(z.shape[1])
    slope = np.linalg.solve(lhs,z.T @ (weight*(y-intercept)))
    return center,scale,intercept,slope


class Study(option.Study):
    methods = METHODS
    project = PROJECT

    def __init__(self,root,seed,pilot):
        self.coefficients = {}
        self.signals = {}
        self.records = []
        super().__init__(root,seed,pilot)

    def model(self,method,stage,date,world,bit,parent,masks,eligible):
        key = method,stage,date,world,bit,parent
        if key not in self.coefficients:
            bank = self.banks[world,bit]
            test = np.array(self.study.dates[stage],dtype="datetime64[D]")
            banned = np.unique(np.r_[test-1,test,test+1])
            use = np.flatnonzero((bank.days+1<date) & ~np.isin(bank.days,banned))
            assert len(use) and (bank.days[use]+1<date).all()
            x = bank.x["observed"][use,-3:]
            if method == "calendar":
                x = x[:,:0]
            elif method == "supply":
                x = x[:,:1]
            y = differences(self.success[world,bit][use],masks,eligible)
            self.coefficients[key] = regression(x,y,bank.days[use])
        return self.coefficients[key]

    def direction(self,method,stage,date,bit,parent,x,masks,eligible,events,default_h):
        estimates = []
        for wi,w in enumerate(fb.pi.WORLDS):
            if method in ("paired","flex"):
                estimate = differences(events[wi],masks,eligible).mean()
            else:
                mean,scale,intercept,slope = self.model(method,stage,date,w,bit,parent,masks,eligible)
                estimate = intercept + ((x[-3:][:len(mean)]-mean)/scale) @ slope
            estimates.append(float(np.clip(estimate,-1.,1.)))
        if method=="flex":
            h = super().direction("flex",stage,date,bit,parent,x,masks,eligible,events,default_h)
        else:
            h = direction(estimates,default_h)
        self.signals[method,stage,date,bit,parent,tuple(x)] = estimates
        return h

    def live(self,case,stage,world,plan,method):
        start = len(self.audit)
        masks,trace = seq.Study.live(self,case,stage,world,plan,method)
        if method=="flex":
            other = self.root/option.PROJECT/self.study.out.name/f"{stage}_{world}_flex.npz"
            if other.exists():
                with np.load(other) as f:
                    np.testing.assert_array_equal(masks,f["mask"])
                    np.testing.assert_array_equal(trace,f["trace"])
        log = {(e["day"],e["member"]):e for e in self.audit[start:]}
        neutral = fb.planner.contrast.physical(case.neutral)
        cost = fb.planner.contrast.physical(case.paths[seq.MASKS]).swapaxes(0,1)
        # After the trajectory is chosen, expose both branches for scoring.
        events = option.passes(cost-neutral[:,None],neutral[...,0])
        step = 15+6*((case.code-1)//3)
        for t in np.unique(step[case.code>0]):
            rows = np.flatnonzero((case.code>0)&(step==t))
            observations,_,_ = fb.observed_prefix(case,rows,t,plan)
            for r,x in zip(rows,observations):
                rec = log[case.day[r],case.member[r]]
                if not rec["neighbors"]:
                    continue
                date = np.datetime64(case.day[r],"D")
                bit,parent = int(plan[r])%2,rec["parent"]
                signal = self.signals[method,stage,date,bit,parent,tuple(x)]
                eligible = np.flatnonzero((seq.MASKS%2==bit)&(seq.cal.COUNTS[seq.MASKS ^ parent]<=2))
                y = differences(events[r:r+1],seq.MASKS,eligible).item()
                h = (rec["at45"]>>1)&1
                self.records.append(dict(stage=stage,world=world,method=method,day=case.day[r],member=case.member[r],
                                         parent=parent,high=h,target=y,raw=signal[0],refit=signal[1],
                                         estimate=signal[fb.pi.WORLDS.index(world)],correct=int(y!=0 and h==int(y>0))))
        return masks,trace


def fixtures():
    assert direction([.2,-.5],1)==0 and direction([-.1,.2],0)==1
    assert direction([.2,-.2],1)==1 and direction([.2,-.2],0)==0
    x = np.array([[1.],[1.],[4.]])
    days = np.array([0,0,1])
    labels = np.array([0,0,1])
    for v,z in zip(regression(x,labels,days),regression(x[1:],labels[1:],days[1:])):
        np.testing.assert_allclose(v,z)
    assert regression(x[:,:0],labels,days)[2]==.5


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    fixtures()
    if a.seed is not None:
        s=Study(a.root,a.seed,a.pilot)
        s.run(a.pilot)
        if not a.pilot:
            pd.DataFrame(s.records).to_csv(s.study.out/"contrasts.csv",index=False)
    else:
        for name in ("metrics","decisions","contrasts"):
            df=pd.concat([pd.read_csv(a.root/PROJECT/f"s{i}"/f"{name}.csv").assign(seed=i) for i in range(10,15)])
            df.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                df.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            if name=="contrasts":
                df["informative"]=df.target!=0
                df["squared_error"]=(df.estimate-df.target)**2
                df.groupby(["seed","method","stage","world"]).agg(count=("target","size"),one=("informative","sum"),
                    correct=("correct","sum"),mse=("squared_error","mean")).to_csv(HERE/"discrimination.csv")
