"""Apply a single observable trend-based correction in closed loop."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e693"))
from handback import ReturnControl, LiveDecisions, WeeklyTable, pi, prior, first_directions, simulate

PROJECT = "e698_online_lead"
MODES = {"current": 0, "lead": 4}
LIMITS = np.array([4., 2.])


class OnlineCorrection:
    def __init__(self, code, cold, horizon):
        self.early = ReturnControl(code, cold, "request")
        self.horizon = horizon
        self.previous = None
        self.acted = np.zeros(len(code), bool)
        self.records = []

    def __call__(self, t, env, obs, actor, command, guard, base):
        command = self.early(t, env, obs, actor, command, guard, base)
        current = np.column_stack((obs[:, 0], obs[:, 2:5].max(axis=1))).astype(float)
        forecast = current if self.previous is None else current + self.horizon * (current - self.previous)
        self.previous = current
        eligible = self.early.enabled & self.early.used & (t-self.early.start >= 15) & (t < 95) & ~self.acted
        above = forecast > LIMITS
        direction = above[:, 0].astype(int) - above[:, 1].astype(int)
        rows = eligible & (direction != 0)
        changed = np.zeros(len(actor), bool)
        if rows.any():
            assert guard.bias is None and guard.do_bias is None
            np.testing.assert_array_equal(pi.old.action_to_air(command)[rows], base[rows])
            request = pi.old.action_to_air(actor)
            wanted = np.clip(request + direction * pi.LIMIT, 0, pi.AIR_MAX)
            prop = actor.copy()
            prop[rows] = pi.request_for(wanted[rows], request[rows], actor.dtype)
            safe, _ = guard(obs, prop, env)
            diff = direction * (pi.old.action_to_air(safe) - base)
            changed = rows & (wanted != request) & (diff > 0) & (diff <= pi.LIMIT)
            command[changed] = safe[changed]
        self.acted |= changed
        self.records.append(np.column_stack((eligible, direction, changed, base, pi.old.action_to_air(command))))
        return command


def run(root, seed, stages):
    study = pi.HistoricalStudy(seed, root / PROJECT)
    pi.calendar_windows(study, ("fit", "check"))
    rules = pd.read_csv(HERE.parent/"e691/rules.csv").query("mode=='joint'").set_index("cutoff")
    for stage in stages:
        dates = list(study.dates[stage])
        for world in ("raw","refit"):
            name = f"{stage}_{world}.npz"
            suffix = Path(f"s{seed}") / name
            with np.load(root/"e690_earlier_supply_pairs"/suffix) as f:
                code,cold,first,low,high,day,member = (f[k] for k in ("code","cold","first","low","high","day","member"))
            with np.load(root/"e693_return_flow_limit"/suffix) as f:
                anchor = f["request"]
                np.testing.assert_array_equal(day, f["day"])
                np.testing.assert_array_equal(member, f["member"])
            cut = pd.DatetimeIndex(day if stage=="fit" else [min(dates)]*len(day)).to_period("W-SUN").start_time
            policy = rules.loc[cut.strftime("%Y-%m-%d")]
            gate = policy["first"].to_numpy()
            np.testing.assert_array_equal(gate < 0, cold)
            def first_node(rows, before, now):
                flags = first_directions(prior.cluster.sensors(before, now))
                return np.where(cold[rows], first[rows], flags[np.arange(len(rows)), gate[rows].clip(0)])
            output = dict(day=day, member=member)
            for mode,horizon in MODES.items():
                ctrl = OnlineCorrection(code,cold,horizon)
                tail = LiveDecisions([WeeklyTable(k) for k in policy["tail"]])
                trace,_ = simulate(study,world,dates,code,first,low|~cold,high|~cold,np.zeros(len(code),int),
                                   choose_at=tail,choose_first=first_node,after_supply=ctrl)
                data = np.stack(ctrl.records,axis=1)
                eligible,direction,acted,base,air = data.transpose(2,0,1)
                changed = acted.astype(bool)
                before = ~np.maximum.accumulate(changed,axis=1)
                np.testing.assert_array_equal(trace[before],anchor[before])
                np.testing.assert_array_equal(trace[:,:,0],air)
                np.testing.assert_array_equal(changed,eligible.astype(bool)&(air!=base))
                assert not changed[:,95:].any() and (changed.sum(axis=1)<=1).all()
                delta = ((air-base)*direction)[changed]
                assert ((delta>0)&(delta<=pi.LIMIT)).all()
                # Reconstruct every eligible decision from the prior trajectory measurements.
                actual = trace[...,1:]
                for i,t in zip(*np.where(eligible)):
                    assert t >= 2
                    projected = actual[i,t-1] + horizon*(actual[i,t-1]-actual[i,t-2])
                    expected = int(projected[0]>4) - int(projected[1]>2)
                    assert expected == direction[i,t]
                output[mode],output[mode+"_meter"] = trace,data
                print(seed,stage,world,mode,"acted",changed.sum(),flush=True)
            with TemporaryDirectory(dir=study.out) as tmp:
                p = Path(tmp)/name
                np.savez_compressed(p,**output)
                p.replace(study.out/name)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    p.add_argument("--stage",nargs="+",default=("fit","check"),choices=("fit","check"))
    args = p.parse_args()
    run(args.root,args.seed,args.stage)
