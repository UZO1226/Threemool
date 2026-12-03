"""Predict the physical cost of replacing the two suffix commands from the measured 60-minute state."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e516"))
import option

seq = option.seq
cal = seq.cal
fb = seq.fb
METHODS = ("baseline","mean_do","sensor_do","joint","anticipate")
METRICS = ("air","nh","do","mean_nh")
PROJECT = "e520_suffix_cost_contrasts"


def fit(x, y, days):
    _, index, sizes = np.unique(days,return_inverse=True,return_counts=True)
    weights = 1./sizes[index]
    center = np.average(x,axis=0,weights=weights)
    scale = np.sqrt(np.average((x-center)**2,axis=0,weights=weights))
    scale[scale<1e-8] = 1.
    standardized = (x-center)/scale
    targets = y.reshape(len(y),-1)
    intercept = np.average(targets,axis=0,weights=weights)
    lhs = standardized.T @ (weights[:,None]*standardized) + np.eye(x.shape[1])
    rhs = standardized.T @ (weights[:,None]*(targets-intercept))
    return center,scale,intercept,np.linalg.solve(lhs,rhs)


class Study(option.Study):
    project = PROJECT
    methods = METHODS

    def __init__(self,root,seed,pilot):
        self.models = {}
        self.pairs = []
        super().__init__(root,seed,pilot)

    def predict_differences(self, stage, date, world, prefix, x, calendar, slots):
        key = stage,date,world,prefix,calendar
        bank = self.later[world,prefix]
        if key not in self.models:
            test = np.array(self.study.dates[stage],dtype="datetime64[D]")
            blocked = np.unique(np.r_[test-1,test,test+1])
            past = np.flatnonzero((bank.days+1<date)&~np.isin(bank.days,blocked))
            assert len(past) and (bank.days[past]+1<date).all()
            hist = bank.x["water"][past,-3:]
            inputs = hist[:,:0] if calendar else hist
            costs = bank.delta[past[:,None],slots]
            self.models[key] = fit(inputs,costs-costs[:,:1],bank.days[past])
        mean,scale,intercept,slope = self.models[key]
        pred = intercept+((x[-3:][:len(mean)]-mean)/scale) @ slope
        return pred.reshape(len(slots),2,4)

    def decide(self,method,date,stage,parent,prefix,x,*,predictor=None):
        masks = seq.MASKS[seq.MASKS%2==prefix%2]
        slots = np.flatnonzero(masks%4==prefix)
        allowed = np.flatnonzero(cal.COUNTS[masks[slots]^parent]<=2)
        default = np.searchsorted(masks[slots],(parent & ~3)|prefix)
        costs, volumes, counts = [], [], []
        for w in fb.pi.WORLDS:
            bank = self.later[w,prefix]
            near,_ = self.neighbors(bank,"water",date,stage,x)
            if not len(near):
                return int(masks[slots[default]]),0,None
            costs.append(bank.delta[near[:,None],slots].mean(0))
            volumes.append(bank.volume[near].mean(0))
            counts.append(len(near))
        cost = np.stack(costs)
        volumes = np.stack(volumes)
        base = seq.preferred(cal.scores(cost,volumes),allowed,default)
        estimate = cost.copy()
        if method!="baseline":
            for wi,w in enumerate(fb.pi.WORLDS):
                predict = self.predict_differences if predictor is None else predictor
                pred = predict(stage,date,w,prefix,x,method=="mean_do",slots)
                pair = pred-pred[base]
                if method in ("mean_do","sensor_do"):
                    estimate[wi,...,2] = cost[wi,base,:,2]+pair[...,2]
                else:
                    assert method=="joint"
                    estimate[wi] = cost[wi,base]+pair
        np.testing.assert_allclose(estimate[:,base],cost[:,base],atol=1e-8,rtol=0)
        choice = seq.preferred(cal.scores(estimate,volumes),allowed,base)
        valid_masks = masks[slots[allowed]]
        details = int(masks[slots[base]]),valid_masks,estimate[:,allowed]-estimate[:,base,None]
        return int(masks[slots[choice]]),min(counts),details

    def begin(self,method,date,stage,original,x):
        if method=="anticipate":
            return seq.Study.begin(self,"anticipate",date,stage,original,x)
        return super().begin("flex",date,stage,original,x)

    def advance(self,method,date,stage,parent,at45,n,features,row):
        if not n:
            return at45,0
        mode = "joint" if method=="anticipate" else method
        return self.decide(mode,date,stage,parent,at45%4,features["water"][row])[:2]

    def downstream(self,stage,parent,prefix,world,row):
        key = stage,parent,prefix,world,row
        bank = self.later[world,prefix]
        if key not in self.donor_cache:
            mask,_,_ = self.decide("joint",bank.days[row],stage,parent,prefix,bank.x["water"][row])
            masks = seq.MASKS[seq.MASKS%2==prefix%2]
            self.donor_cache[key] = bank.delta[row,np.searchsorted(masks,mask)]
        return self.donor_cache[key]

    def live(self,case,stage,world,plan,method):
        first = len(self.audit)
        picks,trace = seq.Study.live(self,case,stage,world,plan,method)
        if method=="baseline":
            with np.load(self.root/option.PROJECT/self.study.out.name/f"{stage}_{world}_flex.npz") as f:
                np.testing.assert_array_equal(picks,f["mask"])
                np.testing.assert_array_equal(trace,f["trace"])
        decisions = {(e["day"],e["member"]):e for e in self.audit[first:]}
        physical = fb.planner.contrast.physical(case.paths[seq.MASKS])
        steps = 15+6*((case.code-1)//3)
        wi = fb.pi.WORLDS.index(world)
        for step in np.unique(steps[case.code>0]):
            rows = np.flatnonzero((case.code>0)&(steps==step))
            x45,_,before = fb.observed_prefix(case,rows,step,plan)
            prefix = picks[rows]%4
            flow = case.paths[prefix,rows,step,0]
            measured = seq.later_features(x45,flow,before,case.sensors[3+prefix,rows])["water"]
            for i,r in enumerate(rows):
                d = decisions[case.day[r],case.member[r]]
                if not d["neighbors"]:
                    continue
                mode = "joint" if method=="anticipate" else method
                chosen,_,details = self.decide(mode,np.datetime64(case.day[r],"D"),stage,d["parent"],prefix[i],measured[i])
                assert chosen==picks[r]
                base,options,pred = details
                for j,mask in enumerate(options):
                    if mask==base:
                        continue
                    actual = physical[np.searchsorted(seq.MASKS,mask),r]-physical[np.searchsorted(seq.MASKS,base),r]
                    for ei,end in enumerate((95,120)):
                        rec = dict(stage=stage,world=world,method=method,day=case.day[r],member=case.member[r],
                                   end=end,anchor=base,mask=mask,chosen=chosen)
                        for k,name in enumerate(METRICS):
                            rec[name]=actual[ei,k]
                            rec["pred_"+name]=pred[wi,j,ei,k]
                        self.pairs.append(rec)
        return picks,trace


def errors(df):
    scored=df.copy()
    for name in METRICS:
        scored[name]=(scored[name]-scored["pred_"+name]).abs()
    groups=["seed","stage","world","method","end"]
    paths=scored.groupby(groups+["day","member"])[list(METRICS)].mean()
    return paths.groupby(groups).mean()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is not None:
        s=Study(a.root,a.seed,a.pilot)
        s.run(a.pilot)
        if not a.pilot:
            pd.DataFrame(s.pairs).to_csv(s.study.out/"pairs.csv",index=False)
    else:
        for name in ("metrics","decisions","pairs"):
            t=pd.concat([pd.read_csv(a.root/PROJECT/f"s{i}"/f"{name}.csv").assign(seed=i) for i in range(10,15)])
            if name=="pairs":
                errors(t).to_csv(HERE/"pair_errors.csv")
            else:
                t.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                t.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
