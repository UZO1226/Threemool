"""Limit a rising request for one hour after an actual intervention, retaining Park's brake."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e691"))
from operate import LiveDecisions,WeeklyTable,first_directions,prior,pi,simulate

PROJECT = "e693_return_flow_limit"
MODES = ("request","delivered","fixed")


class ReturnControl:
    def __init__(self,code,cold,mode):
        self.start = np.where(code>0,12+6*((code-1)//3),120)
        self.enabled = (code>0)&~cold
        self.used = np.zeros(len(code),bool)
        self.mode = mode
        self.previous_request = self.previous_air = None
        self.records = []

    def __call__(self,t,env,obs,actor,command,guard,base):
        request = pi.old.action_to_air(actor)
        supply = pi.old.action_to_air(command)
        offset = t-self.start
        self.used |= (offset>=0)&(offset<11)&(supply!=base)
        eligible = self.enabled&self.used&(offset>=11)&(offset<15)
        amount = np.zeros(len(actor))
        candidate = base.copy()
        if eligible.any():
            assert guard.bias is None and guard.do_bias is None
            np.testing.assert_array_equal(supply[eligible],base[eligible])
            rise = (request-self.previous_request if self.mode=="request" else
                    base-self.previous_air if self.mode=="delivered" else np.full(len(actor),pi.LIMIT))
            amount[eligible] = np.minimum(request[eligible],np.clip(rise[eligible],0,pi.LIMIT))
            proposal = actor.copy()
            r = amount>0
            if r.any():
                proposal[r] = pi.request_for(request[r]-amount[r],request[r],actor.dtype)
                alternative,_ = guard(obs,proposal,env)
                candidate = pi.old.action_to_air(alternative)
                take = r&(candidate<base)&(candidate>=base-pi.LIMIT)
                command[take] = alternative[take]
        self.previous_request = request
        self.previous_air = pi.old.action_to_air(command)
        self.records.append(np.column_stack([request,base,eligible,amount,candidate,self.previous_air]))
        return command


def run(root,seed,stages):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    rules = pd.read_csv(HERE.parent/"e691/rules.csv").query("mode=='joint'").set_index("cutoff")
    for stage in stages:
        dates = list(study.dates[stage])
        for world in ("raw","refit"):
            filename = f"{stage}_{world}.npz"
            suf = Path(f"s{seed}")/filename
            with np.load(root/"e690_earlier_supply_pairs"/suf) as old,np.load(root/"e691_joint_supply_policy"/suf) as orig:
                code,cold,first,low,high,day,member = (old[k] for k in ("code","cold","first","low","high","day","member"))
                trace0,cmd0 = orig["joint"],orig["joint_commands"]
            with np.load(root/"e692_request_correction_meter"/suf) as meters:
                meter0 = meters["joint"]
            cut = pd.DatetimeIndex(day if stage=="fit" else [min(dates)]*len(day)).to_period("W-SUN").start_time
            r = rules.loc[cut.strftime("%Y-%m-%d")]
            np.testing.assert_array_equal(cold,r["first"].to_numpy()<0)
            active = code>0
            outputs = dict(day=day,member=member,code=code)
            for mode in MODES:
                tail = LiveDecisions([WeeklyTable(k) for k in r["tail"]])
                def first_node(rows,before,now):
                    flags = first_directions(prior.cluster.sensors(before,now))
                    picked = flags[np.arange(len(rows)),r["first"].to_numpy()[rows].clip(0)]
                    selected = np.where(cold[rows],first[rows],picked)
                    np.testing.assert_array_equal(selected,cmd0[rows,0])
                    return selected
                ctrl = ReturnControl(code,cold,mode)
                trace,_ = simulate(study,world,dates,code,first,low|~cold,high|~cold,np.zeros(len(code),int),
                    choose_at=tail,choose_first=first_node,after_supply=ctrl)
                np.testing.assert_array_equal(tail.digits[active],cmd0[active,1:])
                data = np.stack(ctrl.records,axis=1)
                req,base,eligible,amount,candidate,air = data.transpose(2,0,1)
                np.testing.assert_array_equal(air,trace[:,:,0])
                offset = np.arange(120)[None,:]-ctrl.start[:,None]
                old_used = ((meter0[:,:,1]!=meter0[:,:,2])&(offset>=0)&(offset<11)).any(axis=1)
                allowed = (active&~cold&old_used)[:,None]&(offset>=11)&(offset<15)
                np.testing.assert_array_equal(eligible,allowed)
                delta = req-np.roll(req,1,axis=1) if mode=="request" else base-np.roll(air,1,axis=1)
                if mode=="fixed":
                    delta = np.full(delta.shape,pi.LIMIT)
                np.testing.assert_array_equal(amount,np.where(allowed,np.minimum(req,np.clip(delta,0,pi.LIMIT)),0))
                accepted = (amount>0)&(candidate<base)&(candidate>=base-pi.LIMIT)
                np.testing.assert_array_equal(air[allowed],np.where(accepted,candidate,base)[allowed])
                before_first = np.cumsum(accepted,axis=1)==0
                np.testing.assert_array_equal(trace[before_first],trace0[before_first])
                np.testing.assert_array_equal(req[before_first],meter0[:,:,0][before_first])
                np.testing.assert_array_equal(base[before_first],meter0[:,:,1][before_first])
                outputs[mode] = trace
                outputs[mode+"_meter"] = data
                print(seed,stage,world,mode,int(accepted.sum()),"accepted",flush=True)
            with TemporaryDirectory(dir=study.out) as tmp:
                dest = Path(tmp)/filename
                np.savez_compressed(dest,**outputs)
                dest.replace(study.out/filename)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,nargs="+",choices=range(10,15),required=True)
    p.add_argument("--stage",nargs="+",choices=("fit","check"),default=["fit","check"])
    args = p.parse_args()
    for seed in args.seed:
        run(args.root,seed,args.stage)
