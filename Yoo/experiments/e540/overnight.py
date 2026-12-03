"""Choose feedback plans using separate overnight oxygen costs and expanded mature-date support."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e536 import policies

METHODS=("five","five_tail","twenty","twenty_tail")
PROJECT="e540_overnight_policy_cost"


class Study(policies.Study):
    project=PROJECT
    methods=METHODS
    rule_counts=dict.fromkeys(METHODS,5)
    day_limits={"twenty":20,"twenty_tail":20}

    def __init__(self,root,seed,pilot):
        self.queries=[]
        super().__init__(root,seed,pilot)

    def neighbors(self, bank, method, date, stage, x, max_dates=5):
        near, distance=super().neighbors(bank, method, date, stage, x, max_dates)
        if max_dates>5:
            old,_=super().neighbors(bank, method, date, stage, x)
            np.testing.assert_array_equal(near[:5],old)
            blocked=np.array(self.study.dates[stage],dtype="datetime64[D]")
            days=bank.days[near]
            assert not np.isin(days,np.r_[blocked-1,blocked,blocked+1]).any()
        return near,distance

    def select_candidate(self,method,date,stage,costs,volumes,counts):
        score=policies.seq.cal.scores(costs,volumes)
        violation,air=policies.fb.prior.direct.scores(score)
        base=min(range(len(air)),key=lambda i:(violation[i],air[i]))
        tail=costs[:,:,1,2]-costs[:,:,0,2]
        worst=tail.max(axis=0)
        scale=policies.fb.prior.effect.stable.UNIT[2]
        augmented=np.maximum(violation,np.round(worst/scale,10))
        best=min(range(len(air)),key=lambda i:(augmented[i],air[i]))
        use=method.endswith("_tail")
        self.queries.append(dict(method=method,stage=stage,day=str(date),candidates=len(air),
                                 min_dates=min(counts),max_dates=max(counts),
                                 distinct=bool(np.any(np.ptp(tail,axis=1)>1e-8)),changed=best!=base,
                                 old_tail=worst[base],new_tail=worst[best]))
        return best if use else base

    def live(self,case,stage,world,plan,method):
        picks, trace=super().live(case,stage,world,plan,method)
        if method=="five":
            with np.load(self.root/policies.PROJECT/self.study.out.name/f"{stage}_{world}_all.npz") as f:
                np.testing.assert_array_equal(picks,f["mask"])
                np.testing.assert_array_equal(trace,f["trace"])
        return picks,trace


def collect(root):
    def table(name):
        return pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv",float_precision="round_trip").assign(seed=s)
                          for s in range(10,15)])
    metrics,log,queries=(table(k) for k in ("metrics","decisions","queries"))
    for name,data in (("metrics",metrics),("decisions",log),("queries",queries)):
        data.to_csv(HERE/f"{name}.csv",index=False)
    policies.guard.verify(root,HERE,PROJECT,METHODS,[("five",m) for m in METHODS[1:]])
    policies.audit(root,log).to_csv(HERE/"sensor_activity.csv",index=False)
    policies.guard.six_conditions(metrics).to_csv(HERE/"six_conditions.csv",index=False)
    metrics.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    changes=[]
    for (seed,stage,world),g in log.groupby(["seed","stage","world"]):
        for a,b in (("five","five_tail"),("twenty","twenty_tail"),("five","twenty"),("five_tail","twenty_tail")):
            xa,xb=[g[g.method==name].set_index(["day","member"]).sort_index() for name in (a,b)]
            assert xa.index.equals(xb.index)
            np.testing.assert_array_equal(xa[["parent","frozen","neighbors"]],xb[["parent","frozen","neighbors"]])
            changes.append(dict(seed=seed,stage=stage,world=world,first=a,second=b,
                                at45=int((xa.second_flow!=xb.second_flow).sum()),final=int((xa.chosen!=xb.chosen).sum())))
    pd.DataFrame(changes).to_csv(HERE/"changes.csv",index=False)
    date_cols=["seed","stage","world","method"]
    metric=metrics.set_index(date_cols+["end"]).sort_index()
    tail=metric.xs(120,level="end")[["air","nh","do"]]-metric.xs(95,level="end")[["air","nh","do"]]
    for (seed,stage,world,method),v in tail.iterrows():
        folder=f"s{seed}"
        with np.load(root/PROJECT/folder/f"{stage}_{world}_{method}.npz") as f:
            tr=f["trace"][:,95:]
        with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
            off=np.stack([f[k][:,95:] for k in ("air","nh4","max_do")],axis=-1)
        def total(x):
            a,n,o=x.transpose(2,0,1)
            return np.array([.25*a.sum(),15*(n>4).sum(),15*(o>2).sum()])/len(a)
        np.testing.assert_allclose(total(tr)-total(off),v.to_numpy(float),atol=1e-8,rtol=0)
    tail.to_csv(HERE/"overnight.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    if args.seed is None:
        collect(args.root)
    else:
        study=Study(args.root,args.seed,args.pilot)
        study.run(args.pilot)
        if not args.pilot:
            pd.DataFrame(study.queries).to_csv(study.study.out/"queries.csv",index=False)
