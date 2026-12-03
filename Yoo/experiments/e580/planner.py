"""Plan feasible present and remaining guarded air commands in a receding horizon."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e572 import grouped
from e283.feedback import observer

control=grouped.authority
pi=control.dose.pi
PROJECT="e580_receding_air_program"
HORIZON=12
METHODS=("single","bundle")


def forecast(agent,dyn,guard,obs,exo,frac,previous_zone,flow,labels,joint,slot):
    heads=dyn.n_members
    pred=np.repeat(obs,heads,axis=0)
    inflow,ratio,oldzone=(np.repeat(x,heads,axis=0) for x in (exo,frac,previous_zone))
    flow=np.repeat(flow,heads)
    labels=np.repeat(labels,heads)
    particles=np.tile(np.arange(heads),len(obs))
    env=SimpleNamespace(t=0,x={"exo":inflow[:,None],"frac":ratio[:,None]},member=particles)
    state=pred[:,:5].astype(float)
    initial_flow=flow.copy()
    cost=np.zeros((len(flow),4))
    for k in range(HORIZON):
        if k:
            env.state,env.prev_air,env.prev_zone=state,previous,oldzone
            actor=agent.act_det(pred)[:,0]
            cmd,_=guard(pred,actor,env)
            flow=pi.old.action_to_air(cmd)
            if joint and k+slot<=3:
                desired=pi.limits(flow,pi.pi_target(previous,pred[:,0].astype(float),previous_nh),"both")
                mask=(labels>=0)&(desired!=flow)
                proposed=actor.copy()
                proposed[mask]=pi.request_for(desired[mask],flow[mask],actor.dtype)
                alt,_=guard(pred,proposed,env)
                candidate=pi.old.action_to_air(alt)
                high=(labels&(1<<(slot+k)))!=0
                use=mask & pi.inside(candidate-flow,desired-flow) & np.where(high,candidate>flow,candidate<flow)
                flow=np.where(use,candidate,flow)
        previous_nh=pred[:,0].astype(float)
        zone=ratio*flow[:,None]
        state=dyn.step(state,inflow,zone,oldzone,particles)
        pred[:,:5]=state
        pred[:,-1]=flow/pi.AIR_MAX
        cost+=np.column_stack((.25*flow,15*(state[:,0]>4),15*(state[:,2:].max(1)>2),state[:,0]/HORIZON))
        oldzone,previous=zone,flow
    assert np.isfinite(cost).all()
    np.testing.assert_array_equal(initial_flow.reshape(-1,heads)[:,0],initial_flow.reshape(-1,heads)[:,-1])
    return cost.reshape(-1,heads,4).mean(1)


class Planner:
    def __init__(self,study,env,dyn,info,method):
        self.agent,self.env,self.dyn=study.agent,env,dyn
        self.guard=pi.recovery_brake(study.forecast)
        self.parent=info[4]["parent"]
        self.method=method
        self.log=[]
        self.candidates=[]
        self.final=info[5].copy()

    def __call__(self,t,j,rows,picks,obs,base,candidate,accepted):
        assert self.env.t==t
        prefix=picks[rows]%(1<<j)
        options=[]
        sizes=[]
        for r,pre in zip(rows,prefix):
            plans=[m for m in range(15) if m%(1<<j)==pre and m.bit_count()<=3 and (m^int(self.parent[r])).bit_count()<=2]
            if self.method=="single":
                plans=sorted({m% (2<<j) for m in plans})
            options.extend([-1,*plans])
            sizes.append(len(plans)+1)
        label=np.array(options)
        selected=np.repeat(rows,sizes)
        hi=(label>=0)&((label&(1<<j))!=0)
        take=(label>=0)&accepted[selected]&np.where(hi,candidate[selected]>base[selected],candidate[selected]<base[selected])
        flow=np.where(take,candidate[selected],base[selected])
        pred=forecast(self.agent,self.dyn,self.guard,obs[selected],self.env.x["exo"][selected,t],
                      self.env.x["frac"][selected,t],self.env.prev_zone[selected],flow,label,self.method=="bundle",j)
        offset=0
        bits=[]
        for r,n,pre in zip(rows,sizes,prefix):
            plans=label[offset+1:offset+n]
            values=pred[offset+1:offset+n]-pred[offset]
            excess=(values[:,1:]-[0.,0.,.05])/[15.,15.,.05]
            worst=np.maximum(0.,excess.max(1)).round(9)
            mask=15 if self.method=="bundle" else 1<<j
            distance=[((int(m)^int(self.parent[r]))&mask).bit_count() for m in plans]
            best=np.lexsort((plans,distance,values[:,0].round(8),worst))[0]
            for m, distance_to_parent, delta in zip(plans,distance,values):
                self.candidates.append(dict(row=r,step=t,slot=j,plan=m,distance=distance_to_parent,
                                            **dict(zip(("air","nh","do","mean_nh"),delta))))
            chosen=int(plans[best])
            bits.append((chosen>>j)&1)
            self.final[r]=pre+(bits[-1]<<j)
            self.log.append(dict(row=r,step=t,slot=j,prefix=pre,plan=chosen,possibilities=len(plans),
                                 **dict(zip(("p_air","p_nh","p_do","p_mean_nh"),values[best]))))
            offset+=n
        return bits


def physical(trace):
    air,nh,do=trace.T
    return np.array([.25*air.sum(),15*(nh>4).sum(),15*(do>2).sum(),nh.mean()])


def tail(actions, r, prefix, start_slot):
    for k in range(start_slot,4):
        lo,hi,_,_,base=actions[(1<<k)-1+prefix,r]
        assert base==lo or base==hi
        prefix+=(int(base!=lo)<<k)
    return prefix


def run(root,seed,pilot):
    study=pi.HistoricalStudy(seed,root/PROJECT)
    dyn=observer(root)
    decisions,metrics,candidates=[],[],[]
    for stage in ("fit","check"):
        for world in pi.WORLDS:
            info=control.dose.program(root,f"s{seed}",stage,world)
            day,member=info[:2]
            _,_,_,paths,neutral,_=grouped.load_run(root,seed,stage,world)
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
                actions=f["actions"]
            for method in METHODS:
                controller=Planner(study,study.envs[world],dyn,info,method)
                trace=control.live(study,stage,world,info,control.PROGRAMS[0],select_bit=controller)
                rr=np.arange(len(day))
                np.testing.assert_array_equal(trace,paths[controller.final,rr])
                for log in controller.log:
                    r,t,j,p,m=(log[k] for k in ("row","step","slot","prefix","plan"))
                    baseline=tail(actions,r,p,j)
                    plan=m if method=="bundle" else tail(actions,r,m,j+1)
                    base=paths[baseline,r,t:t+HORIZON]
                    alternative=paths[plan,r,t:t+HORIZON]
                    assert len(base)==HORIZON
                    np.testing.assert_array_equal(trace[r,t],alternative[0])
                    observed=physical(alternative)-physical(base)
                    decisions.append(dict(seed=seed,stage=stage,world=world,method=method,day=day[r],member=member[r],
                                          **log,**dict(zip(("air","nh","do","mean_nh"),observed))))
                candidates.extend(dict(stage=stage,world=world,method=method,**v) for v in controller.candidates)
                metrics.extend(control.budget.measures(trace,neutral,dict(seed=seed,stage=stage,world=world,method=method)))
                pi.publish(study.out/f"{stage}_{world}_{method}.npz",day=day,member=member,mask=controller.final,trace=trace)
                print(seed,stage,world,method,len(controller.log),"online selections verified",flush=True)
            if pilot:
                return
    for name,records in (("metrics",metrics),("decisions",decisions),("candidates",candidates)):
        pd.DataFrame(records).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("root",type=Path)
    arg.add_argument("--seed",type=int,choices=range(10,15))
    arg.add_argument("--pilot",action="store_true")
    args=arg.parse_args()
    if args.seed is None:
        for name in ("metrics","decisions"):
            pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
    else:
        run(args.root,args.seed,args.pilot)
