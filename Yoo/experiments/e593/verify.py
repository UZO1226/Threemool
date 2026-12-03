"""Independently replay treatment contrasts and all count-matched physical comparisons."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e581.verify import integrate
from e590.verify import scalar_case
from e591 import stump
from e592.verify import match


def run(root):
    read = lambda p: pd.read_csv(p,float_precision="round_trip")
    entries = read(HERE/"decisions.csv")
    metrics = read(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    prior = read(stump.HERE/"decisions.csv").query("method=='free_tree'")
    count = 0
    for (seed,stage,world),g in prior.groupby(["seed","stage","world"]):
        (day,member,routes,paths,off),code,parent = scalar_case(root,seed,stage,world)
        rr = np.arange(len(day))
        routes = routes[27:]
        saved = entries.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"])
        g = g.set_index(["day","member"])
        base = np.zeros(len(day),int)
        flipped = base.copy()
        gate = np.zeros_like(base,dtype=bool)
        fixed = gate.copy()
        eligible = gate.copy()
        gain = np.zeros(len(day))
        for r,key in enumerate(zip(day,member)):
            if not code[r]:
                continue
            obs = g.loc[key]
            base[r] = flipped[r] = int(obs.program)
            step = 14 + 6*((code[r]-1)//3)
            low,high = paths[routes[[8,16],r],r,step,0]
            if low == high:
                assert key not in saved.index
                continue
            eligible[r] = True
            entry = saved.loc[key]
            before = paths[routes[base[r],r],r,step,0]
            high_first = before == high
            assert low <= before <= high and (high_first or before==low)
            flipped[r] = (8 if high_first else 16)+base[r]%8
            assert flipped[r]==entry.alternative
            x = np.r_[obs[list(stump.tree.FEATURES)].to_numpy(float),int(high_first)]
            gate[r] = (entry.left if entry.field<0 or x[int(entry.field)]<=entry.threshold else entry.right)
            assert gate[r]==entry.sensor
            fixed[r] = entry.constant
            if pd.notna(entry.latest):
                monday = pd.Timestamp(str(day[r])) - pd.Timedelta(days=pd.Timestamp(str(day[r])).weekday())
                assert pd.Timestamp(entry.latest)+pd.Timedelta(days=1)<monday
            losses = []
            for start in (8,16):
                options = []
                for i in range(start,start+8):
                    deficits = []
                    for end in (95,120):
                        neutral = integrate(off[r:r+1],end)
                        delta = integrate(paths[routes[i,r],r:r+1],end)-neutral
                        delta[0] *= 100/neutral[0]
                        deficits.extend((delta-stump.tree.LIMIT)/stump.tree.SCALE)
                    options.append(max(deficits))
                losses.append(min(options))
            gain[r] = losses[int(high_first)]-losses[1-int(high_first)]
            np.testing.assert_allclose(gain[r],entry.benefit,atol=1e-9,rtol=0)
        assert eligible.sum()==len(saved)
        for end in (95,120,191):
            old = paths[routes[base,rr],rr]
            other = paths[routes[flipped,rr],rr]
            neutral = integrate(off,end)
            for method,flags in (("keep",np.zeros_like(gate)),("constant",fixed),("sensor",gate),("shuffle",gate)):
                expected_gain = 0.
                total = np.zeros(4)
                for date in np.unique(day):
                    group = rr[day==date]
                    changes = group[flags[group]]
                    possible = combinations(group[eligible[group]],len(changes)) if method=='shuffle' else [changes]
                    phys,benefits = [],[]
                    for selected in possible:
                        selected = np.asarray(selected,int)
                        applied = np.isin(group,selected)
                        phys.append(integrate(np.where(applied[:,None,None],other[group],old[group]),end))
                        benefits.append(gain[selected].sum())
                    total += np.mean(phys,axis=0)*len(group)/len(day)
                    expected_gain += np.mean(benefits)
                row = metrics.loc[seed,stage,world,method,end]
                match(total,neutral,row)
                np.testing.assert_allclose(expected_gain,row.gain,atol=1e-9,rtol=0)
                assert round(row.changes)==flags.sum()
                count += 1
    assert count==len(metrics)==240
    print(f"Verified {len(entries)} paired contrasts and {count} physical endpoints")


if __name__=="__main__":
    run(Path(sys.argv[1]))
