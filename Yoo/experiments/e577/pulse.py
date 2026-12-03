"""Apply at most one guarded reduction after the first three feedback decisions."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e572 import grouped
from e283.feedback import observer

control = grouped.authority
pi = control.dose.pi
PROJECT = "e577_late_oxygen_pulse"
MODES = ("risk","first")


class Pulse:
    def __init__(self, dyn, code, supported, mode):
        self.dyn = dyn
        self.start = np.where(supported,18+6*((code-1)//3),120)
        self.used = np.zeros(len(code),bool)
        self.mode = mode
        self.log = np.full((len(code),120,7),np.nan)

    def __call__(self,t,env,obs,actor,command,guard):
        active = (t>=self.start) & ~self.used
        if not active.any():
            return command
        base = pi.old.action_to_air(command)
        desired = np.maximum(0.,base-pi.LIMIT)
        request = actor.copy()
        request[active] = pi.request_for(desired[active],base[active],actor.dtype)
        alternate,_ = guard(obs,request,env)
        candidate = pi.old.action_to_air(alternate)
        rows = np.flatnonzero(active & pi.inside(candidate-base,desired-base))
        if not len(rows):
            return command
        r = np.tile(rows,2)
        flow = np.r_[base[rows],candidate[rows]]
        current = (obs[r,:5],env.x["exo"][r,env.t],env.x["frac"][r,env.t]*flow[:,None],env.prev_zone[r])
        nm = self.dyn.n_members
        predicted = self.dyn.step(*(np.tile(x.astype(float),(nm,1)) for x in current),
                                  np.repeat(np.arange(nm),len(r))).reshape(nm,2,len(rows),5)
        bh, ch = predicted[...,0].transpose(1,0,2)
        bo, co = predicted[...,2:].max(-1).transpose(1,0,2)
        nh_cross = ((bh<=4)&(ch>4)).sum(0)
        mean_change = (ch-bh).mean(0)
        avoid = ((bo>2)&(co<=2)).sum(0)
        added = ((bo<=2)&(co>2)).sum(0)
        choose = (nh_cross==0)&(mean_change<=.05)
        if self.mode=="risk":
            choose &= (avoid>0)&(added==0)
        self.log[rows,t] = np.stack((base[rows],candidate[rows],nh_cross,mean_change,avoid,added,choose),axis=1)
        chosen = rows[choose]
        self.used[chosen] = True
        cmd = command.copy()
        cmd[chosen] = alternate[chosen]
        return cmd


def run(root,seed,pilot):
    folder = f"s{seed}"
    study = pi.HistoricalStudy(seed,root/PROJECT)
    dyn = observer(root)
    metrics,activity = [],[]
    for stage in ("fit","check"):
        for world in (("refit",) if pilot else pi.WORLDS):
            info = control.dose.program(root,folder,stage,world)
            days,member,code,_,state,_,_ = info
            _,_,menus,paths,neutral,_ = grouped.load_run(root,seed,stage,world)
            rr = np.arange(len(days))
            reference = paths[menus[13],rr]
            metrics.extend(control.budget.measures(reference,neutral,dict(seed=seed,stage=stage,world=world,mode="reference")))
            for mode in MODES:
                pulse = Pulse(dyn,code,state["neighbors"]>0,mode)
                trace = control.live(study,stage,world,info,control.PROGRAMS[13],after_command=pulse)
                log = pulse.log
                available = np.isfinite(log[:,:,0])
                val = log[available]
                test = (val[:,2]==0)&(val[:,3]<=.05)
                if mode=="risk":
                    test &= (val[:,4]>0)&(val[:,5]==0)
                np.testing.assert_array_equal(test,val[:,6])
                used = log[:,:,6]==1
                assert (used.sum(1)<=1).all() and (val[:,1]<val[:,0]).all() and (val[:,0]-val[:,1]<=pi.LIMIT+1e-8).all()
                first = np.where(used.any(1), used.argmax(1), 120)
                assert (first>=pulse.start).all()
                before = np.arange(120)<first[:,None]
                np.testing.assert_array_equal(trace[before],reference[before])
                np.testing.assert_array_equal(trace[:,:,0][used],log[:,:,1][used])
                np.testing.assert_array_equal(reference[:,:,0][used],log[:,:,0][used])
                metrics.extend(control.budget.measures(trace,neutral,dict(seed=seed,stage=stage,world=world,mode=mode)))
                for r in rr:
                    immediate = (trace[r,first[r],0]-reference[r,first[r],0])*.25 if first[r]<120 else 0.
                    effect = (trace[r,:,0]-reference[r,:,0]).sum()*.25
                    activity.append(dict(seed=seed,stage=stage,world=world,mode=mode,day=days[r],member=member[r],
                                         first=first[r],tested=int(available[r].sum()),votes=int(np.nansum(log[r,:,4])),
                                         immediate_air=immediate,subsequent_air=effect-immediate,
                                         oxygen_delta=15*int((trace[r,:,2]>2).sum()-(reference[r,:,2]>2).sum())))
                pi.publish(study.out/f"{stage}_{world}_{mode}.npz",day=days,member=member,first=first,trace=trace,log=log)
                print(seed,stage,world,mode,used.sum(),"pulses validated",flush=True)
            if pilot:
                return
    for name,records in (("metrics",metrics),("activity",activity)):
        pd.DataFrame(records).to_csv(study.out/f"{name}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    if args.seed is None:
        for name in ("activity","metrics"):
            pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)]).to_csv(HERE/f"{name}.csv",index=False)
    else:
        run(args.root,args.seed,args.pilot)
