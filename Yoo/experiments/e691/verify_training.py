"""Evaluate every chosen four-stage rule on its own mature physical treatment histories."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from joint_four import HERE,FIRST,ENDS,MODES,LIMIT,SCALE,replay,sensor


def endpoints(trace):
    values = []
    for e in ENDS:
        air,nh,do = trace[...,:e,:].transpose(2,0,1)
        values.append(np.column_stack((air.sum(axis=1)/4,(nh>4).sum(axis=1)*15,
                                       (do>2).sum(axis=1)*15,nh.mean(axis=1))))
    return np.stack(values,axis=1)


def validate(root):
    plans = pd.read_csv(HERE/"rules.csv")
    decisions = plans.query("days>=2").reset_index(drop=True)
    totals = np.zeros((len(decisions),5,2,2,4))
    base = np.zeros_like(totals)
    for seed in range(10,15):
        for w,world in enumerate(("raw","refit")):
            src = root/"e678_unique_prefix_donors"/f"s{seed}"/world
            sizes = np.zeros(len(decisions),int)
            for file in sorted(src.glob("batch_*.npz")):
                with np.load(file) as f:
                    day,code,off = f["day"],f["code"],f["neutral"]
                active = code>0
                time = 14+6*((code[active]-1)//3)
                mature = day.astype("datetime64[D]")+1
                neutral = endpoints(off)
                with np.load(root/"e681_both_first_supplies"/f"s{seed}"/world/file.name) as f:
                    paths = f["paths"]
                    np.testing.assert_array_equal(f["day"],day[active])
                histories = np.empty((2,len(time),6,15))
                for direction in (0,1):
                    for b in range(6):
                        for i,t in enumerate(time):
                            trajectory = paths[12*direction+2*b,i]
                            histories[direction,i,b] = np.concatenate([sensor(trajectory,t+j) for j in (1,2,3)])
                rr = np.arange(len(time))
                for row in decisions.itertuples():
                    used = mature<np.datetime64(row.cutoff)
                    if not used.any():
                        continue
                    selected = np.zeros(len(time),int)
                    axis,low,high = FIRST[row.first]
                    for i in rr:
                        v = sensor(paths[0,i],time[i])[axis] if axis>=0 else 0
                        side = high if v>0 else low
                        selected[i] = 12*side+replay(row.tail,histories[side,i])
                    ix = (row.Index,seed-10,w)
                    raw = endpoints(paths[selected,rr])
                    totals[ix] += (raw-neutral[active])[used[active]].sum(axis=0)
                    base[ix] += neutral[used].sum(axis=0)
                    sizes[row.Index] += used.sum()
            assert (sizes>0).all()
            changes = totals[:,seed-10,w]
            changes[...,0] = 100*changes[...,0]/base[:,seed-10,w,:,0]
            changes[...,1:] /= sizes[:,None,None]
    for row,cost in zip(decisions.itertuples(),totals):
        group = [i for i in range(5) if i+10!=row.omitted]
        gap = max(0,((cost[group]-LIMIT)/SCALE).max())
        air = cost[group,...,0].max()
        np.testing.assert_allclose([gap,air],[row.gap,row.worst_air],atol=1e-8,rtol=0)
    print(len(decisions),"weekly mature training costs verified from raw intervention histories")


if __name__=="__main__":
    validate(Path(sys.argv[1]))
