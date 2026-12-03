"""Read saved weekly tables and exercise decisions inside the 15-minute process loop."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from sensor_tables import HERE,KEY,MODES,START,LATER,TRIPLES
from e683.live import LiveDecisions,simulate,source,pi,native


class WeeklyTable:
    def __init__(self,identifier):
        a,b,c = TRIPLES[identifier]
        self.nodes = START[a],LATER[b],LATER[c]

    def choose(self,node,observed):
        t = 0 if node==0 else 1 if node<=3 else 2
        assert observed.shape==(5*(t+1),)
        axis,low,high = self.nodes[t]
        signal = observed[5*t+axis] if axis>=0 else 0
        if axis==0:
            signal -= observed[5*(t-1)]
        return [high if signal>0 else low]


def run(root,method,directory=HERE):
    rules = pd.read_csv(directory/"rules.csv").query("mode==@method")
    conditional = "context" in rules.columns
    rules = rules.set_index(["context","cutoff"] if conditional else "cutoff")
    decisions = pd.read_csv(directory/"decisions.csv").query("mode==@method").set_index(KEY).sort_index()
    inputs = native.reached.logs()
    records = []
    for seed in range(10,15):
        study = pi.HistoricalStudy(seed,root/f"{directory.name}_sensor_replay")
        pi.calendar_windows(study,("fit","check"))
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell = seed,stage,world
                day,code,first,low,high,bounds,reference = source(root,cell,inputs)
                rr = np.arange(len(day))
                g = decisions.loc[cell].loc[list(zip(day,rr%5))]
                cutoff = pd.to_datetime(day) if stage=="fit" else pd.DatetimeIndex([min(study.dates["check"])]*len(day))
                cut = cutoff.to_period("W-SUN").start_time.strftime("%Y-%m-%d")
                ctx = np.where(code,3*first.astype(int)+np.where(low,np.where(high,2,0),1),2)
                if conditional:
                    np.testing.assert_array_equal(ctx,g.context)
                np.testing.assert_array_equal(cut,g.cutoff)
                ids = rules.loc[list(zip(ctx,cut)) if conditional else cut,"rule"].to_numpy()
                np.testing.assert_array_equal(ids,g.rule)
                runtime = LiveDecisions([WeeklyTable(i) for i in ids])
                trace,ends = simulate(study,world,list(study.dates[stage]),code,first,low,high,
                                      np.zeros(len(day),int),choose_at=runtime)
                active = code>0
                assert (runtime.digits[~active]==-1).all()
                np.testing.assert_array_equal(runtime.digits[active] @ [4,2,1],g.arm[active])
                np.testing.assert_array_equal(trace,reference[g.arm.to_numpy(),rr])
                np.testing.assert_array_equal(ends[active],bounds[active])
                records.append(dict(seed=seed,stage=stage,world=world,mode=method,active=active.sum(),
                                    decisions=3*active.sum(),transitions=120*len(day)))
                print(cell,method,"matched",flush=True)
    pd.DataFrame(records).to_csv(directory/f"live_{method}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("method",choices=MODES)
    args = p.parse_args()
    run(args.root,args.method)
