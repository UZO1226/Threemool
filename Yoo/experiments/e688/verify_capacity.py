"""Enumerate every steady rule directly on the archived reached-prefix trajectories."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from joint_selection import HERE,KEY,LIMIT,SIZE,replay,prior
from contexts import PROJECT,sources,reached
from check_history import sensor,physical


def verify(root):
    original = pd.read_csv(HERE.parent/"e683/decisions.csv").query("mode=='requested'").set_index(KEY).sort_index()
    rules = pd.read_csv(HERE/"rules.csv").set_index(["mode","cutoff"])
    decisions = pd.read_csv(HERE/"decisions.csv").set_index(KEY).sort_index()
    cap = pd.read_csv(HERE/"static_capacity.csv").set_index(["seed","stage"])
    inputs = reached.logs()
    counts = 0
    day_ids = ["day","member"]
    for (seed,stage),cell in cap.iterrows():
        passes = np.ones(len(SIZE),bool)
        worst = np.full(len(SIZE),np.inf)
        for world in ("raw","refit"):
            key = seed,stage,world
            day,member,code,_,off,release,_ = sources(root,key,inputs)
            idx = pd.MultiIndex.from_arrays([day,member],names=day_ids)
            old = original.loc[key].loc[idx]
            with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
                paths = np.stack([release,f["traces"]],axis=1).reshape(12,*off.shape)
            rr = np.arange(len(day))
            table = np.empty((len(day),len(SIZE)),int)
            for i in rr:
                t = 15+6*((code[i]-1)//3) if code[i] else 2
                features = np.stack([np.concatenate([sensor(path[i],t+j) for j in range(3)]) for path in paths[::2]])
                table[i] = [replay(k,features) for k in range(len(SIZE))]
            for mode,group in decisions.loc[key].groupby("mode"):
                g = group.loc[idx]
                ids = rules.loc[list(zip([mode]*len(rr),old.cutoff)),"rule"].to_numpy()
                np.testing.assert_array_equal(ids,g.rule)
                np.testing.assert_array_equal(table[rr,ids],g.arm)
            table[old.step.to_numpy()<0] = 0
            for end in prior.nearby.ENDS:
                raw = physical(paths,end)
                baseline = physical(off,end).mean(axis=0)
                diff = raw[table,rr[:,None]].mean(axis=0)-baseline
                diff[:,0] *= 100/baseline[0]
                passes &= (diff<=LIMIT+1e-9).all(axis=1)
                worst = np.minimum(worst,-diff[:,0])
            counts += table.size
        assert passes.sum()==cell.passing
        if passes.any():
            assert passes[int(cell.rule)]
            np.testing.assert_allclose(worst[passes].max(),cell.worst_saving,atol=1e-9)
    print(f"{counts} candidate assignments and all frozen decisions independently checked")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
