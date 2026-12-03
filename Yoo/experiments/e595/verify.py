"""Reconstruct short-window inputs, downstream paths and matched-choice expected outcomes."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e590.verify import scalar_case
from e581.verify import integrate
from e592.verify import match, SENSORS


def verify(root):
    logs = pd.read_csv(HERE/"decisions.csv",float_precision="round_trip")
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","method","end"])
    checked = 0
    activity = []
    for (seed,stage,world),frame in logs.groupby(["seed","stage","world"]):
        (day,member,routes,paths,off),code,parent = scalar_case(root,seed,stage,world)
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as src:
            actions = src["actions"]
        routes = routes[27:]
        rr = np.arange(len(day))
        for method,sub in frame.groupby("method"):
            table = sub.set_index(["day","member"])
            tail = np.zeros(len(day),int)
            prog = np.zeros(len(day),int)
            menu = np.zeros((9,len(day)),int)
            for r in rr:
                if not code[r]:
                    menu[:,r] = parent[r]
                    continue
                row = table.loc[day[r],member[r]]
                p = prog[r] = int(row.program)
                menu[:,r] = routes[[p,*range(8*(p//8),8*(p//8)+8)],r]
                t = 14+6*((code[r]-1)//3)
                offset = int(method!="before")
                step = t + offset
                prefix = routes[p,r]%2
                node = 1+prefix if offset else 0
                path = paths[routes[p,r],r]
                now,last = (path[k,1:].astype(np.float32).astype(float) for k in (step-1,step-2))
                low,high,_,_,base = actions[node,r]
                obs = np.r_[now,now-last,.25*path[step-1,0],(high-base)+(low-base)]
                np.testing.assert_allclose(obs,row[SENSORS].to_numpy(float),atol=1e-8,rtol=0)
                for mask in np.unique(menu[:,r]):
                    np.testing.assert_array_equal(paths[mask,r,:t+1],path[:t+1])
                tail[r] = row.left if row.field<0 or obs[int(row.field)]<=row.threshold else row.right
                assert tail[r]==row["tail"]
            original = paths[menu[0],rr]
            chosen = paths[menu[tail,rr],rr]
            active = rr[code!=0]
            step = 14+6*((code[active]-1)//3)
            changes = np.stack([chosen[active,step+j,0]!=original[active,step+j,0] for j in range(4)])
            assert not changes[0].any()
            activity.append(dict(seed=seed,stage=stage,world=world,method=method,active=len(active),
                                 changed=changes.any(0).sum(),at45=changes[1].sum(),at60=changes[2].sum(),at75=changes[3].sum()))
            for end in (95,120,191):
                baseline = integrate(off,end)
                match(integrate(paths[menu[tail,rr],rr],end),baseline,metrics.loc[seed,stage,world,method,end])
                checked += 1
                if method!="after":
                    continue
                average = np.zeros(4)
                for date in np.unique(day):
                    group = rr[day==date]
                    active = group[code[group]!=0]
                    local = np.flatnonzero(code[group]!=0)
                    outcomes = []
                    for seq in set(permutations(tail[active])):
                        assigned = tail[group].copy()
                        assigned[local] = seq
                        outcomes.append(integrate(paths[menu[assigned,group],group],end))
                    average += np.mean(outcomes,axis=0)*len(group)/len(rr)
                match(average,baseline,metrics.loc[seed,stage,world,"shuffle",end])
                checked += 1
    assert checked==len(metrics)==300
    pd.DataFrame(activity).to_csv(HERE/"activity.csv",index=False)
    print(f"Replayed {len(logs)} decisions, same first deliveries and {checked} physical evaluations")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
