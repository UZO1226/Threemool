"""Replan three remaining guarded commands using the first delivered flow and water response."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e484"))
import lookahead as prior

planner=prior.effect.planner
pi=prior.terminal.pi
IDS=prior.direct.IDS
PROJECT="e500_replan_after_first_delivery"
METHODS=("unchanged","prior","forecast","observed","innovation")


def water(x):
    return np.column_stack((x[:,0],x[:,2:5].max(1)))


def columns(common,before,estimated,after,method):
    if method=="prior":
        return common
    if method=="forecast":
        extra=estimated-before
    elif method=="observed":
        extra=after-before
    else:
        assert method=="innovation"
        extra=after-estimated
    return np.column_stack((common,extra))


def observed_prefix(case, rows, t, plan):
    """Reconstruct measurements available just before the second scheduled command."""
    bits = plan[rows] % 2
    recent = case.paths[0, rows[:, None], t-1+np.arange(-3, 0)]
    low, high = case.actions[0, rows, :2].T
    flow = np.where(bits, high, low)
    np.testing.assert_array_equal(flow, case.paths[bits, rows, t-1, 0])
    common = np.column_stack((planner.features(recent, low, high), np.full(len(rows), t-1), flow))
    before, after = case.sensors[0, rows], case.sensors[1+bits, rows]
    np.testing.assert_array_equal(water(after), case.paths[bits, rows, t-1, 1:].astype(np.float32))
    values = np.column_stack((common, water(after).astype(float)-water(before).astype(float)))
    return values, before, after


@dataclass
class Bank:
    days:np.ndarray
    x:dict
    delta:np.ndarray
    volume:np.ndarray


class Study:
    project = PROJECT
    methods = METHODS
    masks = IDS

    def feature_method(self, method):
        return method

    def __init__(self,root,seed):
        self.root=root
        self.study=pi.HistoricalStudy(seed,root/self.project)
        self.inlet=prior.Inlet(root)
        self.dyn=prior.model.quality.observer(root)
        self.banks={}
        self.audit=[]
        for world in pi.WORLDS:
            case=planner.expanded.load(root,seed,world)
            self.build(case,world)

    def predict(self,dates,t,obs,exo,frac,last_zone,flow):
        clean,known=self.inlet(dates,t,obs,exo)
        nxt=prior.model.quality.forecast(self.dyn,clean[:,:5],known,frac*flow[:,None],last_zone)
        return water(nxt)

    def build(self,case,world):
        rows=np.flatnonzero(case.code)
        dates=case.day[rows].astype("datetime64[D]")
        start=14+6*((case.code[rows]-1)//3)
        recent=case.paths[0,rows[:,None],start[:,None]+np.arange(-3,0)]
        low,high=case.actions[0,rows,:2].T
        pre=planner.features(recent,low,high)
        initial=case.sensors[0,rows]
        before=water(initial).astype(float)
        np.testing.assert_array_equal(before,recent[:,-1,1:].astype(np.float32))
        neutral=planner.contrast.physical(case.neutral[rows])
        for bit,flow in enumerate((low,high)):
            masks=self.masks[self.masks%2==bit]
            first=case.paths[bit,rows,start]
            np.testing.assert_array_equal(first[:,0],flow)
            after=first[:,1:].astype(np.float32).astype(float)
            estimate=np.empty_like(after)
            for t in np.unique(start):
                ids=np.flatnonzero(start==t)
                rec=[self.study.days[str(d)] for d in dates[ids]]
                exo=np.stack([r["exo"][t] for r in rec])
                frac=np.stack([r["frac"][t] for r in rec])
                prev=np.stack([r["frac"][t-1] for r in rec])*recent[ids,-1,0,None]
                estimate[ids]=self.predict(dates[ids],int(t),initial[ids],exo,frac,prev,flow[ids])
            common=np.column_stack((pre,start,flow))
            x={m:columns(common,before,estimate,after,m) for m in METHODS[1:]}
            chosen=case.paths[masks[:,None],rows]
            delta=(planner.contrast.physical(chosen)-neutral).swapaxes(0,1)
            self.banks[world,bit]=Bank(dates,x,delta,neutral[...,0])

    def neighbors(self, bank, method, date, stage, x, max_dates=5):
        days=bank.days
        blocked=np.array(self.study.dates[stage],dtype="datetime64[D]")
        banned=np.unique(np.r_[blocked-1,blocked,blocked+1])
        keep=np.flatnonzero((days+1<date)&~np.isin(days,banned))
        if not len(keep):
            return keep, None
        hist=bank.x[method][keep]
        scale=hist.std(0)
        scale[scale<1e-8]=1.
        dist=np.square((hist-x)/scale).sum(1)
        order=keep[np.argsort(dist,kind="stable")]
        _,first=np.unique(days[order],return_index=True)
        near=order[np.sort(first)[:max_dates]]
        assert len(near)==len(np.unique(days[near])) and (days[near]+1<date).all()
        return near, (bank.x[method][near]-x)/scale

    def choose(self,method,date,stage,original,x):
        bit=original%2
        masks=IDS[IDS%2==bit]
        scores=[]
        counts=[]
        for world in pi.WORLDS:
            bank=self.banks[world,bit]
            near, _ = self.neighbors(bank, method, date, stage, x)
            if not len(near):
                return original,0
            cost=bank.delta[near].mean(0)
            cost[...,0]*=100/bank.volume[near].mean(0)
            scores.append((cost-prior.effect.stable.LIMIT)/prior.effect.stable.UNIT)
            counts.append(len(near))
        _,(j,)=prior.direct.best_index(np.concatenate(scores,axis=1))
        return int(masks[j]),min(counts)

    def decision_inputs(self, values, case, rows, plan, base, candidate, accepted):
        return values

    def probe_inputs(self, values, dates, step, previous, current):
        return values

    def live(self,case,stage,world,plan,method):
        start=np.where(case.code>0,12+6*((case.code-1)//3),120)
        dates=case.day.astype("datetime64[D]")
        n=len(dates)
        env=self.study.envs[world]
        picks=plan.copy()
        common=np.zeros((n,8))
        before=np.zeros((n,2))
        predicted=np.zeros((n,2))
        visited=np.zeros(n,int)
        def choose(t,obs,log,base,goal,candidate,accepted):
            action=(t==start)&(candidate<base)
            rows=np.flatnonzero(t==start+2)
            if len(rows):
                recent=np.stack([v[rows] for v in log[-3:]],axis=1)
                other=np.where(accepted,candidate,base)
                low=np.minimum(base,other)[rows]
                high=np.maximum(base,other)[rows]
                flow=np.where(plan[rows]%2,high,low)
                np.testing.assert_array_equal(obs[rows],case.sensors[0,rows])
                np.testing.assert_array_equal(flow,case.paths[plan[rows],rows,t,0])
                f=planner.features(recent,low,high)
                common[rows]=np.column_stack((f,np.full(len(rows),t),flow))
                before[rows]=water(obs[rows])
                predicted[rows]=self.predict(dates[rows],t,obs[rows],env.x["exo"][rows,t],
                                             env.x["frac"][rows,t],env.prev_zone[rows],flow)
            rows=np.flatnonzero(t==start+3)
            if len(rows):
                after=water(obs[rows]).astype(float)
                np.testing.assert_array_equal(after,case.paths[plan[rows],rows,t-1,1:].astype(np.float32))
                np.testing.assert_array_equal(common[rows,-1],log[-1][rows,0])
                if method!="unchanged":
                    values=columns(common[rows],before[rows],predicted[rows],after,self.feature_method(method))
                    values=self.decision_inputs(values,case,rows,plan,base,candidate,accepted)
                    values=self.probe_inputs(values,dates[rows],t,case.sensors[0,rows],obs[rows])
                    for i,r in enumerate(rows):
                        chosen,count=self.choose(method,dates[r],stage,int(plan[r]),values[i])
                        assert (chosen%2)==(plan[r]%2)
                        picks[r]=chosen
                        self.audit.append(dict(stage=stage,world=world,method=method,day=case.day[r],
                                               member=case.member[r],step=t,original=plan[r],chosen=chosen,neighbors=count,
                                               nh_error=after[i,0]-predicted[r,0],do_error=after[i,1]-predicted[r,1]))
                visited[rows]+=1
            rows=np.flatnonzero((t>=start+2)&(t<start+6))
            if len(rows):
                high=(picks[rows]&(1<<(t-start[rows]-2)))!=0
                action[rows]=np.where(high,candidate[rows]>base[rows],candidate[rows]<base[rows])
            return action
        trace,_=pi.simulate(self.study,world,self.study.dates[stage],case.code,"both",initial_pulse=False,recovery_switch=choose)
        np.testing.assert_array_equal(visited,case.code>0)
        np.testing.assert_array_equal(trace,case.paths[picks,np.arange(n)])
        return picks,trace

    def run(self,pilot):
        dest=self.study.out
        records=[]
        for stage in ("fit","check"):
            for world in pi.WORLDS:
                case=planner.prior.load(self.root,self.study.seed,stage,world)
                name=f"{stage}_{world}"
                with np.load(self.root/"e496_cross_policy_costs"/dest.name/f"{name}_close.npz") as f:
                    plan,original=f["mask"],f["trace"]
                    for k in ("day","member"):
                        np.testing.assert_array_equal(getattr(case,k),f[k])
                neutral=planner.contrast.physical(case.neutral).mean(0)
                time=np.arange(120)
                release=np.where(case.code>0,15+6*((case.code-1)//3),120)
                fixed=time<release[:,None]
                for m in self.methods:
                    picks,trace=self.live(case,stage,world,plan,m)
                    np.testing.assert_array_equal(trace[fixed],original[fixed])
                    if m=="unchanged":
                        np.testing.assert_array_equal(trace,original)
                    d=planner.contrast.physical(trace).mean(0)-neutral
                    for i,n in enumerate((95,120)):
                        pct=-100*d[i,0]/neutral[i,0]
                        safe=(d[i,1:]<=np.array([0,0,.05])+1e-9).all()
                        records.append(dict(seed=self.study.seed,stage=stage,world=world,method=m,end=n,
                                            saving_pct=pct,air=d[i,0],nh=d[i,1],do=d[i,2],mean_nh=d[i,3],
                                            safe=safe,half=safe and pct>=.5-1e-9,changed=int((picks!=plan).sum()),
                                            paths=int((trace!=original).any(axis=(1,2)).sum())))
                    if not pilot:
                        pi.publish(dest/f"{name}_{m}.npz",day=case.day,member=case.member,mask=picks,trace=trace)
                print(self.study.seed,stage,world,"verified all replanned paths",flush=True)
                if pilot:
                    assert any(r["neighbors"]>0 for r in self.audit)
                    return
        pd.DataFrame(records).to_csv(dest/"metrics.csv",index=False)
        pd.DataFrame(self.audit).to_csv(dest/"decisions.csv",index=False)


def collect(root):
    for key in ("metrics","decisions"):
        d=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{key}.csv").assign(seed=s) for s in range(10,15)])
        d.to_csv(HERE/f"{key}.csv",index=False)
        if key=="metrics":
            d.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        collect(a.root)
    else:
        Study(a.root,a.seed).run(a.pilot)
