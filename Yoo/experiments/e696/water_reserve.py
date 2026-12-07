"""Allocate a measured air reserve to guarded, predicted water-quality improvements."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e693"))
from handback import LiveDecisions,WeeklyTable,ReturnControl,first_directions,prior,pi,simulate

PROJECT = "e696_water_recovery"
MODES = ("budget","free","cut_only")
LIMITS = np.array([4.,2.])
COLUMNS = ("eligible","risk","credit","balance","base","air","base_nh","base_do","next_nh","next_do",
           "up_offer","down_offer","up_improves","down_improves")


def predict(guard,obs,env,air):
    return np.column_stack([guard._mu_at(obs,env,air),guard._do_at(obs,env,air).max(axis=1)])


class WaterReserve:
    def __init__(self,code,cold,mode):
        self.early = ReturnControl(code,cold,"request")
        self.mode = mode
        self.credit = np.zeros(len(code))
        self.spent = np.zeros(len(code))
        self.count = np.zeros(len(code),int)
        self.records = []

    def __call__(self,t,env,obs,actor,command,guard,base):
        command = self.early(t,env,obs,actor,command,guard,base)
        direct = pi.old.action_to_air(command)
        offset = t-self.early.start
        introductory = (offset>=11)&(offset<15)
        self.credit[introductory] += (base[introductory]-direct[introductory])/4
        available = np.maximum(0,self.credit-self.spent)
        eligible = self.early.enabled & self.early.used & (offset>=15) & (t<95) & (self.count<4)
        size = len(self.count)
        risk = np.zeros(size,bool)
        predicted = np.full((size,2),np.nan)
        chosen = predicted.copy()
        offers = np.zeros((size,2),bool)
        improves = np.zeros_like(offers)
        if eligible.any():
            assert guard.members=="others" and guard.bias is None and guard.do_bias is None
            np.testing.assert_array_equal(base[eligible],direct[eligible])
            predicted = predict(guard,obs,env,base)
            excess = np.maximum(predicted/LIMITS-1,0)
            risk = eligible&(excess>0).any(axis=1)
            chosen = predicted.copy()
            best_count = (excess>0).sum(axis=1)
            worst = excess.max(axis=1)
            selected_air = base.copy()
            request = pi.old.action_to_air(actor)
            for side,direction in enumerate((1,-1)):
                cap = np.full(size,pi.LIMIT)
                if direction==1:
                    if self.mode=="cut_only":
                        continue
                    if self.mode=="budget":
                        cap = np.minimum(cap,4*available)
                wanted = np.clip(request+direction*cap,0,pi.AIR_MAX)
                try_it = risk&(wanted!=request)
                if not try_it.any():
                    continue
                prop = actor.copy()
                prop[try_it] = pi.request_for(wanted[try_it],request[try_it],actor.dtype)
                safe,_ = guard(obs,prop,env)
                air = pi.old.action_to_air(safe)
                change = direction*(air-base)
                offered = try_it&(change>0)&(change<=cap)
                offers[:,side] = offered
                if not offered.any():
                    continue
                q = predict(guard,obs,env,air)
                gap = np.maximum(q/LIMITS-1,0)
                better = offered&(gap<=excess).all(axis=1)&(gap<excess).any(axis=1)
                improves[:,side] = better
                n = (gap>0).sum(axis=1)
                h = gap.max(axis=1)
                take = better&((n<best_count)|((n==best_count)&((h<worst)|((h==worst)&(air<selected_air)))))
                best_count[take],worst[take],selected_air[take] = n[take],h[take],air[take]
                command[take] = safe[take]
                chosen[take] = q[take]
        final = pi.old.action_to_air(command)
        self.spent += np.where(eligible,np.maximum(0,final-base)/4,0.)
        self.count += eligible&(final!=base)
        if self.mode=="budget":
            assert (self.spent<=self.credit+1e-9).all()
        self.records.append(np.column_stack([eligible,risk,self.credit,self.credit-self.spent,base,final,
                                              predicted,chosen,offers,improves]))
        return command


def run(root,seed,stages):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    rules = pd.read_csv(HERE.parent/"e691/rules.csv").query("mode=='joint'").set_index("cutoff")
    for stage in stages:
        dates = list(study.dates[stage])
        for world in ("raw","refit"):
            filename = f"{stage}_{world}.npz"
            suffix = Path(f"s{seed}")/filename
            with np.load(root/"e690_earlier_supply_pairs"/suffix) as old,np.load(root/"e693_return_flow_limit"/suffix) as ref:
                code,cold,first,low,high,day,member = (old[k] for k in ("code","cold","first","low","high","day","member"))
                anchor = ref["request"]
            cut = pd.DatetimeIndex(day if stage=="fit" else [min(dates)]*len(day)).to_period("W-SUN").start_time
            policy = rules.loc[cut.strftime("%Y-%m-%d")]
            gate = policy["first"].to_numpy()
            np.testing.assert_array_equal(gate<0,cold)
            def first_node(rows,before,now):
                flags = first_directions(prior.cluster.sensors(before,now))
                pick = flags[np.arange(len(rows)),gate[rows].clip(0)]
                return np.where(cold[rows],first[rows],pick)
            outputs = dict(day=day,member=member,code=code,columns=COLUMNS)
            for mode in MODES:
                tail = LiveDecisions([WeeklyTable(k) for k in policy["tail"]])
                ctrl = WaterReserve(code,cold,mode)
                trace,_ = simulate(study,world,dates,code,first,low|~cold,high|~cold,np.zeros(len(code),int),
                                   choose_at=tail,choose_first=first_node,after_supply=ctrl)
                data = np.stack(ctrl.records,axis=1)
                eligible,risk,credit,balance,base,air = np.moveaxis(data[:,:,:6],-1,0)
                changed = eligible.astype(bool)&(air!=base)
                before = np.cumsum(changed,axis=1)==0
                np.testing.assert_array_equal(trace[before],anchor[before])
                np.testing.assert_array_equal(trace[:,:,0],air)
                assert not changed[:,95:].any() and (changed.sum(axis=1)<=4).all()
                assert (np.abs((air-base)[changed])<=pi.LIMIT).all() and risk[changed].all()
                actual_spend = np.cumsum(np.maximum(0,air-base)*eligible/4,axis=1)
                np.testing.assert_allclose(credit-balance,actual_spend,atol=1e-8)
                if mode=="budget":
                    assert balance.min()>=-1e-9
                if mode=="cut_only":
                    assert not ((air>base)&changed).any()
                p = np.maximum(data[:,:,6:8][changed]/LIMITS-1,0)
                q = np.maximum(data[:,:,8:10][changed]/LIMITS-1,0)
                assert (q<=p).all() and (q<p).any(axis=1).all()
                outputs[mode],outputs[mode+"_meter"] = trace,data
                print(seed,stage,world,mode,"risk / up / down",int(risk.sum()),int((changed&(air>base)).sum()),
                      int((changed&(air<base)).sum()),flush=True)
            with TemporaryDirectory(dir=study.out) as tmp:
                dest = Path(tmp)/filename
                np.savez_compressed(dest,**outputs)
                dest.replace(study.out/filename)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--seed",type=int,nargs="+",required=True,choices=range(10,15))
    cli.add_argument("--stage",nargs="+",choices=("fit","check"),default=["fit","check"])
    a = cli.parse_args()
    for seed in a.seed:
        run(a.root,seed,a.stage)
