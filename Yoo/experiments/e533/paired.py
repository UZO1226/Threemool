"""Measure the two continuation values used by the one-edit controller at 60 minutes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e530 import last
from e521.support import measured_states

PROJECT="e533_act_wait_forecasts"
METRICS=("air","nh","do","mean_nh")
METHODS=("wait","act")


def physical(trace):
    air, nh, do = trace.T
    return np.array([.25*air.sum(),15*(nh>4).sum(),15*(do>2).sum(),nh.mean()])


def windows(values):
    early, total = values
    tail = total - early
    tail[-1] = (120*total[-1]-95*early[-1])/25
    return (early,total,tail)


class Study(last.Study):
    project=PROJECT
    methods=METHODS

    def __init__(self, root, seed, pilot):
        super().__init__(root,seed,pilot)
        self.projections={}
        self.paired=[]

    def assess60(self, method, date, stage, parent, prefix, x, old):
        assessment=super().assess60(method,date,stage,parent,prefix,x,old)
        if assessment is not None:
            pending,cost,volume=assessment
            pick=last.seq.preferred(last.seq.cal.scores(cost,volume),np.arange(2),0)
            self.projections[date,stage,parent,prefix,tuple(x)]=(old,pending,pick,cost)
        return assessment

    def advance(self, method, date, stage, parent, at45, n, obs, row):
        result,count=super().advance("one",date,stage,parent,at45,n,obs,row)
        key=date,stage,parent,at45%4,tuple(obs["water"][row])
        if key not in self.projections:
            return result,count
        old,pending,pick,_=self.projections[key]
        assert result==(old,pending)[pick]
        return (old if method=="wait" else pending),count

    def finalize75(self, method, *args):
        return super().finalize75("one",*args)

    def live(self,case,stage,world,plan,method):
        start=len(self.audit)
        picks,trace=last.seq.Study.live(self,case,stage,world,plan,method)
        states=measured_states(case,plan,picks%4)
        log={(r["day"],r["member"]):r for r in self.audit[start:]}
        src=self.root/last.PROJECT/self.study.out.name
        with np.load(src/f"{stage}_{world}_one.npz") as f:
            operating,old_trace=f["mask"],f["trace"]
        wi=last.fb.pi.WORLDS.index(world)
        arm=METHODS.index(method)
        for i,(d,j) in enumerate(zip(case.day,case.member)):
            observed=log.get((d,j))
            key=None
            if observed is not None:
                key=np.datetime64(d,"D"),stage,observed["parent"],observed["at45"]%4,tuple(states[d,j])
            if key not in self.projections:
                assert picks[i]==operating[i]
                np.testing.assert_array_equal(trace[i],old_trace[i])
                continue
            old,pending,pick,cost=self.projections[key]
            assert observed["at60"]==(old,pending)[arm]
            if arm==pick:
                assert picks[i]==operating[i]
                np.testing.assert_array_equal(trace[i],old_trace[i])
            t=observed["step60"]
            np.testing.assert_array_equal(trace[i,:t],old_trace[i,:t])
            intervals=(slice(0,95),slice(0,120),slice(95,120))
            actual=[physical(trace[i,s])-physical(case.neutral[i,s]) for s in intervals]
            np.testing.assert_allclose(windows(actual[:2])[-1],actual[-1],atol=1e-8,rtol=0)
            for end,pred,val in zip(("day","total","tail"),windows(cost[wi,arm]),actual):
                rec=dict(stage=stage,world=world,day=d,member=j,method=method,window=end,
                         at60=observed["at60"],final=picks[i],selected=arm==pick)
                rec.update(zip(METRICS,val))
                rec.update(zip(["pred_"+m for m in METRICS],pred))
                self.paired.append(rec)
        return picks,trace


def collect(root):
    frames=[]
    for s in range(10,15):
        src=root/PROJECT/f"s{s}"
        d=pd.read_csv(src/"branches.csv",float_precision="round_trip")
        keys=["stage","world","day","member","window"]
        a,b=[d[d.method==m].set_index(keys).sort_index() for m in ("act","wait")]
        assert a.index.is_unique and a.index.equals(b.index)
        assert (a.selected != b.selected).all() and ((a.at60 ^ b.at60)==4).all()
        table=a[["selected"]].rename(columns={"selected":"acted"})
        for col in [*METRICS,*["pred_"+m for m in METRICS]]:
            table[col]=a[col]-b[col]
        frames.append(table.reset_index().assign(seed=s))
    paired=pd.concat(frames,ignore_index=True)
    paired.to_csv(HERE/"contrasts.csv",index=False)
    rows=[]
    for group,g in paired.groupby(["seed","stage","world","window"]):
        for m in METRICS:
            pred,actual=g["pred_"+m],g[m]
            sign=lambda x:np.where(x.abs()<1e-8,0,np.sign(x))
            p,v=sign(pred),sign(actual)
            nz=v!=0
            rows.append(dict(zip(("seed","stage","world","window"),group),metric=m,
                             n=len(g), mae=(pred-actual).abs().mean(),zero_mae=actual.abs().mean(),
                             predicted_mean=pred.mean(),actual_mean=actual.mean(),
                             better=int((v<0).sum()),correct_better=int(((v<0)&(v==p)).sum()),
                             worse=int((v>0).sum()),correct_worse=int(((v>0)&(v==p)).sum()),
                             unchanged=int((~nz).sum()),false_change=int(((~nz)&(p!=0)).sum())))
    pd.DataFrame(rows).to_csv(HERE/"errors.csv",index=False)
    air=paired.pivot(index=["seed","stage","world","day","member"],columns="window",values=["air","pred_air"])
    np.testing.assert_allclose(air["air"]["day"]+air["air"]["tail"],air["air"]["total"],atol=1e-8,rtol=0)
    reversals=pd.DataFrame(index=air.index)
    for col in ("air","pred_air"):
        def signs(window):
            v=air[col][window]
            return np.where(v.abs()<1e-8,0,np.sign(v))
        reversals[col]=signs("day")*signs("total")==-1
    reversals["identified"]=reversals.air & reversals.pred_air
    reversals.groupby(level=["seed","stage","world"]).sum().to_csv(HERE/"reversals.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        collect(a.root)
    else:
        study=Study(a.root,a.seed,a.pilot)
        study.run(a.pilot)
        if not a.pilot:
            pd.DataFrame(study.paired).to_csv(study.study.out/"branches.csv",index=False)
