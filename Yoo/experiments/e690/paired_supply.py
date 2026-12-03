"""Branch the delivered 30-minute flow and rerun the frozen downstream sensor controller."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e687"))
from live_tables import KEY,LiveDecisions,WeeklyTable,native,pi,simulate,source
from check_history import physical
from sensor_tables import LIMIT,FIELDS,prior

PROJECT = "e690_earlier_supply_pairs"
ENDS = prior.nearby.ENDS


def capture(root,seed,stages):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    logs = native.reached.logs()
    rules = pd.read_csv(HERE.parent/"e688/rules.csv").query("mode=='four'").set_index("cutoff")
    decisions = pd.read_csv(HERE.parent/"e688/decisions.csv").query("mode=='four'").set_index(KEY).sort_index()
    for stage in stages:
        dates = list(study.dates[stage])
        for world in ("raw","refit"):
            cell = seed,stage,world
            day,code,first,low,high,bounds,original = source(root,cell,logs)
            rr = np.arange(len(day))
            member = rr%5
            g = decisions.loc[cell].loc[list(zip(day,member))]
            cutoff = pd.DatetimeIndex(day if stage=="fit" else [min(dates)]*len(day))
            cut = cutoff.to_period("W-SUN").start_time.strftime("%Y-%m-%d")
            np.testing.assert_array_equal(cut,g.cutoff)
            weekly = rules.loc[cut]
            np.testing.assert_array_equal(weekly.rule,g.rule)
            cold = weekly.days.to_numpy()<2
            old = original[g.arm.to_numpy(),rr]
            active = code>0
            t = np.where(active,14+6*((code-1)//3),119)
            traces,digits = [],[]
            for choice in (False,True):
                callback = LiveDecisions([WeeklyTable(i) for i in weekly.rule])
                path,ends = simulate(study,world,dates,code,np.where(cold,first,choice),
                                     low|~cold,high|~cold,np.zeros(len(day),int),choose_at=callback)
                matched = (cold|((first==choice)&low&high))&active
                np.testing.assert_array_equal(ends[matched],bounds[matched])
                np.testing.assert_array_equal(path[matched],old[matched])
                np.testing.assert_array_equal(callback.digits[matched]@[4,2,1],g.arm.to_numpy()[matched])
                np.testing.assert_array_equal(path[~active],old[~active])
                for i in rr[active]:
                    np.testing.assert_array_equal(path[i,:t[i]],old[i,:t[i]])
                traces.append(path)
                digits.append(callback.digits)
            paths = np.stack(traces)
            at30 = paths[:,rr,t,0]
            assert (at30[0]<=at30[1]).all()
            differ = at30[0]!=at30[1]
            np.testing.assert_array_equal(paths[0,~differ],paths[1,~differ])
            np.testing.assert_array_equal(paths[first.astype(int),rr,t,0],old[rr,t,0])
            _,_,_,_,off,_,_ = native.sources(root,cell,logs)
            target = study.out/f"{stage}_{world}.npz"
            with TemporaryDirectory(dir=study.out) as tmp:
                temp = Path(tmp)/target.name
                np.savez_compressed(temp,day=day,member=member,code=code,t=t,cold=cold,first=first,
                                    low=low,high=high,rule=weekly.rule.to_numpy(),off=off,old=old,
                                    paths=paths,digits=np.stack(digits))
                temp.replace(target)
            print(cell,"30-minute flow changed",int(differ.sum()),"of",int(active.sum()),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,nargs="+",choices=range(10,15),required=True)
    p.add_argument("--stage",nargs="+",choices=("fit","check"),default=["fit","check"])
    a = p.parse_args()
    for s in a.seed:
        capture(a.root,s,a.stage)
