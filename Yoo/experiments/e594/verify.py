"""Check reported common tail witnesses against scalar reconstruction of guarded paths."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e590.verify import scalar_case
from e581.verify import integrate
from e592.verify import match


def verify(root):
    def read(name):
        return pd.read_csv(HERE/name,float_precision="round_trip")
    saved = read("choices.csv")
    metrics = read("metrics.csv").set_index(["seed","stage","method","horizon","world","end"])
    bounds = read("bounds.csv").set_index(["seed","stage","method","horizon"])
    old = read("../e591/decisions.csv").query("method=='free_tree'")
    gate = read("../e593/decisions.csv")
    checked = 0
    for (seed,stage),frame in saved.groupby(["seed","stage"]):
        for world in ("raw","refit"):
            (day,member,routes,paths,neutral),_,_ = scalar_case(root,seed,stage,world)
            routes = routes[27:]
            rr = np.arange(len(day))
            key = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
            base = old.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"]).reindex(key).program.fillna(0).to_numpy(int)
            log = gate.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"])
            for (method,horizon),sub in frame.groupby(["method","horizon"]):
                route = base.copy()
                for date,rows in log.groupby(level="day"):
                    rows = rows.sort_index(level="member")
                    people = rows.index.get_level_values("member").tolist()
                    for j,m in enumerate(people):
                        own = rows.loc[date,m]
                        take = False
                        if method in ("constant","sensor"):
                            take = own[method]
                        elif method.startswith("shift"):
                            source = people[(j-int(method[-1]))%len(people)]
                            take = rows.loc[(date,source),"sensor"]
                        if take:
                            route[key.get_loc((date,m))] = int(own.alternative)
                tails = sub.set_index(["day","member"]).loc[key,"tail"].to_numpy()
                programs = np.where(tails==0,route,8*(route//8)+tails-1)
                path = paths[routes[programs,rr],rr]
                for end in ((95,120) if horizon=="original" else (95,120,191)):
                    record = metrics.loc[seed,stage,method,horizon,world,end]
                    match(integrate(path,end),integrate(neutral,end),record)
                    assert record.water
                    checked+=1
    for key,group in metrics.reset_index().groupby(["seed","stage","method","horizon"]):
        row = bounds.loc[key]
        assert row.water and row.half==group.half.all()
        np.testing.assert_allclose(row.saving,group.saving.min(),atol=1e-8,rtol=0)
    assert checked==len(metrics) and len(bounds)==140 and bounds.water.sum()==saved.groupby(["seed","stage","method","horizon"]).ngroups
    print(f"Reconstructed {checked} physical endpoints for feasible assignments across {len(bounds)} bound cells")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
