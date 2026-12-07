"""Probe controller requests on the unaltered path and replay single reachable changes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e696"))
from water_reserve import COLUMNS, LIMITS, LiveDecisions, ReturnControl, WeeklyTable
from water_reserve import first_directions, pi, prior, simulate

STEPS = (-450, -225, 225, 450)
PROJECT = "e697_alarm_lead"
KEY = ["seed", "stage", "world", "row", "day", "member", "alarm", "first", "lead", "t", "step"]
PROBE = ["eligible", "request", "wanted", "base", "candidate", "available"]
EFFECT = ["delta_air_m3", "delta_nh_minutes", "delta_do_minutes", "alarm_nh_before",
          "alarm_do_before", "alarm_nh_after", "alarm_do_after"]


def run(root, seed, stages):
    study = pi.HistoricalStudy(seed, root / PROJECT)
    pi.calendar_windows(study, ("fit", "check"))
    rules = pd.read_csv(HERE.parent / "e691/rules.csv").query("mode=='joint'").set_index("cutoff")
    for stage in stages:
        for world in ("raw", "refit"):
            suffix = Path(f"s{seed}") / f"{stage}_{world}.npz"
            with np.load(root / "e690_earlier_supply_pairs" / suffix) as f:
                code, cold, first, low, high, day, member = (f[k] for k in ("code","cold","first","low","high","day","member"))
            with np.load(root / "e696_water_recovery" / suffix) as f:
                for name, values in (("day",day),("member",member),("code",code)):
                    np.testing.assert_array_equal(f[name], values)
                np.testing.assert_array_equal(f["columns"], COLUMNS)
                meter = f["free_meter"]
                eligible, risks = meter[:, :, :2].astype(bool).transpose(2,0,1)
                anchor = f["free"]
            dates = list(study.dates[stage])
            cut = pd.DatetimeIndex(day if stage=="fit" else [min(dates)]*len(day)).to_period("W-SUN").start_time
            policy = rules.loc[cut.strftime("%Y-%m-%d")]
            gates = policy["first"].to_numpy()
            np.testing.assert_array_equal(gates < 0, cold)
            def first_node(rows, before, now):
                flags = first_directions(prior.cluster.sensors(before, now))
                return np.where(cold[rows], first[rows], flags[np.arange(len(rows)), gates[rows].clip(0)])
            def replay(callback):
                tail = LiveDecisions([WeeklyTable(k) for k in policy["tail"]])
                return simulate(study, world, dates, code, first, low | ~cold, high | ~cold,
                                np.zeros(len(code),int), choose_at=tail, choose_first=first_node,
                                after_supply=callback)[0]

            early = ReturnControl(code, cold, "request")
            probe_times = np.zeros_like(risks)
            for lead in range(5):
                probe_times[:, :120-lead] |= risks[:, lead:]
            saved = {}
            def survey(t, env, obs, actor, command, guard, base):
                command = early(t, env, obs, actor, command, guard, base)
                target = probe_times[:, t] & eligible[:, t]
                if not target.any():
                    return command
                assert guard.bias is None and guard.do_bias is None
                np.testing.assert_array_equal(pi.old.action_to_air(command)[target], base[target])
                request = pi.old.action_to_air(actor)
                for step in STEPS:
                    wanted = np.clip(request + step, 0, pi.AIR_MAX)
                    rows = target & (request != wanted)
                    prop = actor.copy()
                    prop[rows] = pi.request_for(wanted[rows], request[rows], actor.dtype)
                    safe, _ = guard(obs, prop, env)
                    air = pi.old.action_to_air(safe)
                    change = np.sign(step) * (air - base)
                    valid = rows & (change > 0) & (change <= pi.LIMIT)
                    for i in np.flatnonzero(target):
                        saved[i,t,step] = (request[i],wanted[i],base[i],air[i],bool(valid[i]),safe[i])
                return command

            events = list(zip(*np.where(risks)))
            if events:
                np.testing.assert_array_equal(replay(survey), anchor)
            starts = risks.argmax(axis=1)
            records = []
            for i, alarm in events:
                for lead in range(5):
                    t = alarm - lead
                    for step in STEPS:
                        possible = t>=0 and eligible[i,t]
                        val = saved[i,t,step][:5] if possible else (np.nan,)*4+(False,)
                        records.append((seed,stage,world,i,day[i],member[i],alarm,alarm==starts[i],lead,t,step,possible,*val))
            frame = pd.DataFrame(records, columns=KEY+PROBE)
            assert not frame.loc[(frame.lead==0)&(frame.step.abs()==450),"available"].any()
            result = []
            first_rows = frame.loc[frame["first"]==True]
            print(seed,stage,world,"survey matched, first feasible requests",int(first_rows.available.sum()),flush=True)
            for (lead,step), group in first_rows.groupby(["lead","step"]):
                chosen = group[group.available==True]
                trace = anchor
                if len(chosen):
                    early_branch = ReturnControl(code,cold,"request")
                    schedule = dict(zip(chosen.row,chosen.t))
                    def branch(t,env,obs,actor,command,guard,base):
                        command = early_branch(t,env,obs,actor,command,guard,base)
                        for i,when in schedule.items():
                            if when == t:
                                info = saved[i,t,step]
                                assert pi.old.action_to_air(actor)[i] == info[0] and base[i] == info[2]
                                command[i] = info[-1]
                        return command
                    trace = replay(branch)
                    changed = np.zeros_like(risks)
                    for row in chosen.itertuples():
                        changed[row.row,row.t] = True
                        assert trace[row.row,row.t,0] == row.candidate
                    before = ~np.maximum.accumulate(changed, axis=1)
                    np.testing.assert_array_equal(trace[before],anchor[before])
                for row in group.itertuples():
                    i,alarm = row.row,row.alarm
                    base,alt = anchor[i],trace[i]
                    delta_minutes = 15*((alt[:,1:]>LIMITS).sum(axis=0)-(base[:,1:]>LIMITS).sum(axis=0))
                    result.append((*[getattr(row,k) for k in KEY],row.eligible,row.available,
                        (alt[:,0]-base[:,0]).sum()/4,*delta_minutes,*base[alarm,1:],*alt[alarm,1:]))
            effects = pd.DataFrame(result,columns=KEY+["eligible","available"]+EFFECT)
            for name, data in (("probes",frame),("effects",effects)):
                data.to_csv(study.out / f"{stage}_{world}_{name}.csv",index=False)
            print(seed,stage,world,"alarm steps",len(events),"first",int(risks.any(axis=1).sum()),
                  "feasible first requests",int(first_rows.available.sum()),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seed",type=int,required=True,choices=range(10,15))
    parser.add_argument("--stage",nargs="+",choices=("fit","check"),default=("fit","check"))
    args = parser.parse_args()
    run(args.root,args.seed,args.stage)
