"""Run the frozen decisions inside the simulator using only live prefix observations."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from retrain import HERE, KEY, MODES, Controller, prior
from e680.replay import simulate, source, pi, native

PROJECT = "e683_retrained_controllers"


class LiveDecisions:
    def __init__(self,controllers):
        self.controllers = controllers
        self.observations = np.full((len(controllers),15),np.nan)
        self.digits = np.full((len(controllers),3),-1,int)

    def __call__(self,minute,rows,before,now):
        when = {45:0,60:1,75:2}[minute]
        assert (self.digits[rows,:when]>=0).all() and (self.digits[rows,when:]<0).all()
        start = 5*when
        self.observations[rows,start:start+5] = prior.cluster.sensors(before,now)
        nodes = np.zeros(len(rows),int)
        if when:
            rank,bit = self.digits[rows,:2].T
            nodes = 1+rank if when==1 else 4+2*rank+bit
        chosen = np.empty(len(rows),int)
        for j,(row,node) in enumerate(zip(rows,nodes)):
            chosen[j] = self.controllers[row].choose(node,self.observations[row,:start+5])[0]
        self.digits[rows,when] = chosen
        return chosen


def run(root,seed,stage,mode,*,directory=HERE,checkpoint=None,model_type=Controller,context_mode=None):
    original = mode=="native"
    path = root/PROJECT/("native_controllers.npz" if original else "controllers.npz")
    if checkpoint is not None:
        path = checkpoint
    if original:
        log = pd.read_csv(HERE.parent/"e672/decisions.csv").query("mode=='pool'")
    else:
        log = pd.read_csv(directory/"decisions.csv").query("mode==@mode")
    log = log.set_index(KEY)
    logs = native.reached.logs()
    with np.load(path) as archive:
        models = {k[:-7]:model_type.restore(archive,k[:-7]) for k in archive if k.endswith("_center")}
    records = []
    for s in seed:
        study = pi.HistoricalStudy(s,path.parent)
        pi.calendar_windows(study,("fit","check"))
        for part in stage:
            for world in ("raw","refit"):
                key = s,part,world
                day,code,first,low,high,bounds,expected = source(root,key,logs)
                rr = np.arange(len(day))
                ids = pd.MultiIndex.from_arrays([[v]*len(day) for v in key]+[day,rr%5],names=KEY)
                decisions = log.loc[ids]
                # Upstream requested directions are fixed by the existing controller.
                permitted = np.where(low,np.where(high,2,0),1)
                joint = np.where(code>0,3*first.astype(int)+permitted,2)
                labels = ["native"]*len(rr)
                if not original:
                    ctx = {"requested":joint,"first_full":3*(joint//3)+2,"low_full":np.full(len(rr),2)}[context_mode or mode]
                    np.testing.assert_array_equal(ctx,decisions.training_context)
                    labels = ctx.astype(str)
                runner = LiveDecisions([models[f"{tag}_{cut}"] for tag,cut in zip(labels,decisions.cutoff)])
                # Only the three upstream indications enter playback. Outcome traces are used below.
                trace,ends = simulate(study,world,list(study.dates[part]),code,first,low,high,
                                      np.zeros(len(rr),int),choose_at=runner)
                active = code>0
                assert (runner.digits[~active]==-1).all() and (runner.digits[active]>=0).all()
                predicted = runner.digits[active] @ np.array([4,2,1])
                np.testing.assert_array_equal(predicted,decisions.arm[active])
                np.testing.assert_array_equal(trace,expected[decisions.arm.to_numpy(),rr])
                np.testing.assert_array_equal(ends[active],bounds[active])
                records.append(dict(seed=s,stage=part,world=world,mode=mode,active=active.sum(),rows=len(rr),
                                    live_choices=3*active.sum(),physical_transitions=120*len(rr)))
                print(s,part,world,mode,len(predicted),"active paths matched",flush=True)
    if set(seed)==set(range(10,15)) and set(stage)=={"fit","check"}:
        pd.DataFrame(records).to_csv(directory/f"live_{mode}.csv",index=False)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,nargs="+",default=list(range(10,15)),choices=range(10,15))
    p.add_argument("--stage",nargs="+",default=["fit","check"],choices=("fit","check"))
    p.add_argument("--mode",choices=("native",*MODES),default="native")
    a = p.parse_args()
    run(a.root,a.seed,a.stage,a.mode)
