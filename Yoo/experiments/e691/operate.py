"""Operate a frozen weekly four-decision policy from live process measurements."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from joint_four import HERE,FIRST,MODES,ENDS,prior,sensor,first_directions
from live_tables import LiveDecisions,WeeklyTable,pi,simulate

PROJECT = "e691_joint_supply_policy"


def run(root,seed,stages,policies=None,methods=MODES):
    if policies is None:
        policies = pd.read_csv(HERE/"rules.csv")
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    for stage in stages:
        dates = list(study.dates[stage])
        for world in ("raw","refit"):
            file = f"{stage}_{world}.npz"
            with np.load(root/"e690_earlier_supply_pairs"/f"s{seed}"/file) as archive:
                day,member,code,old_first,low,high,old,ref,old_rule,old_cold = (
                    archive[k] for k in ("day","member","code","first","low","high","old","paths","rule","cold"))
            rr = np.arange(len(day))
            np.testing.assert_array_equal(day,np.repeat(dates,5))
            np.testing.assert_array_equal(member,rr%5)
            cut = pd.DatetimeIndex(day if stage=="fit" else [min(dates)]*len(day)).to_period("W-SUN").start_time
            active = code>0
            t = np.where(active,14+6*((code-1)//3),119)
            outputs = {}
            for mode in methods:
                rules = policies.query("mode==@mode").set_index("cutoff").loc[cut.strftime("%Y-%m-%d")]
                gate = rules["first"].to_numpy()
                tails = rules["tail"].to_numpy()
                cold = gate<0
                np.testing.assert_array_equal(cold,old_cold)
                picked = np.full(len(day),-1,int)
                runtime = LiveDecisions([WeeklyTable(k) for k in tails])

                def choose_first(rows,before,now):
                    assert (picked[rows]<0).all()
                    observations = prior.cluster.sensors(before,now)
                    selected = first_directions(observations)[np.arange(len(rows)),gate[rows].clip(0)]
                    selected = np.where(cold[rows],old_first[rows],selected)
                    picked[rows] = selected
                    return selected

                trace,_ = simulate(study,world,dates,code,old_first,low|~cold,high|~cold,
                                   np.zeros(len(day),int),choose_at=runtime,choose_first=choose_first)
                assert (picked[~active]==-1).all() and np.isin(picked[active],[0,1]).all()
                np.testing.assert_array_equal(trace[~active|cold],old[~active|cold])
                for i in rr[active]:
                    # Reconstruct thresholds and reached digits from raw data, independently of the callback.
                    if not cold[i]:
                        axis,a,b = FIRST[gate[i]]
                        signal = sensor(trace[i],t[i])[axis] if axis>=0 else 0
                        assert picked[i]==(b if signal>0 else a)
                    np.testing.assert_array_equal(trace[i,:t[i]+1],ref[picked[i],i,:t[i]+1])
                    table = WeeklyTable(tails[i]).nodes
                    for j,(axis,a,b) in enumerate(table):
                        values = sensor(trace[i],t[i]+1+j)
                        signal = values[axis] if axis>=0 else 0
                        if axis==0:
                            signal -= sensor(trace[i],t[i]+j)[0]
                        assert runtime.digits[i,j]==(b if signal>0 else a)
                if mode=="frozen":
                    np.testing.assert_array_equal(tails,old_rule)
                    np.testing.assert_array_equal(trace,ref[picked.clip(0),rr])
                outputs[mode] = trace
                outputs[mode+"_commands"] = np.column_stack([picked,runtime.digits])
                print(seed,stage,world,mode,"verified",flush=True)
            if set(methods)==set(MODES):
                with TemporaryDirectory(dir=study.out) as tmp:
                    dest = Path(tmp)/file
                    np.savez_compressed(dest,day=day,member=member,code=code,**outputs)
                    dest.replace(study.out/file)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--seed",type=int,nargs="+",choices=range(10,15),required=True)
    cli.add_argument("--stage",nargs="+",choices=("fit","check"),default=["fit","check"])
    args = cli.parse_args()
    for seed in args.seed:
        run(args.root,seed,args.stage)
