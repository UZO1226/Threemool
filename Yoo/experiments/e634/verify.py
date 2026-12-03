"""Recompute each last-action contrast from scalar routes and a common incoming history."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e629 import verify as prior

plant = prior.prior
COLS = plant.COLS


def run(root):
    source = pd.read_csv(HERE.parent/"e632/decisions.csv").query("mode=='both'").groupby(plant.KEY)
    observed = pd.read_csv(plant.part.late.HERE/"decisions.csv").query("method=='after'").groupby(plant.KEY)
    menus = pd.read_csv(plant.HERE/"decisions.csv").query("method=='table'").groupby(plant.KEY)
    planned = pd.read_csv(HERE.parent/"e628/offers.csv").groupby(plant.KEY)
    pairs = pd.read_csv(HERE/"pairs.csv").set_index(plant.KEY+plant.ID)
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(plant.KEY+["method","end"])
    seen = 0
    for key,group in source:
        (day,member,routes,paths,off),code,_ = plant.scalar_case(root,*key)
        rr = np.arange(len(day))
        ix = pd.MultiIndex.from_arrays([day,member],names=plant.ID)
        slots = planned.get_group(key).set_index(plant.ID).loc[ix][["low_keep","low_change","high_keep","high_change"]].to_numpy()
        src = observed.get_group(key).set_index(plant.ID).reindex(ix)
        rank = menus.get_group(key).set_index(plant.ID).reindex(ix)[plant.AC].fillna(0).to_numpy(int)
        options = routes[27+plant.part.late.options(src.program.fillna(0).to_numpy(int)),rr[:,None]]
        masks = options[rr[:,None],rank]
        tr = paths[masks,rr[:,None]]
        original = group.set_index(plant.ID).loc[ix]
        prefix = original.leaf.to_numpy()//2
        selected = original["rank"].to_numpy()
        low, high, risk = (selected.copy() for _ in range(3))
        live = np.zeros(len(day),bool)
        with np.load(root/"e416_four_flow_choices"/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as f:
            actions = f["actions"]
        for r in np.flatnonzero(code):
            t = int(17+6*((code[r]-1)//3))
            keep = slots[r,prefix[r]]
            path = tr[r,keep]
            available = [a for a in range(5) if np.array_equal(path[:t],tr[r,a,:t])]
            if len({tr[r,a,t,0] for a in available})<2:
                continue
            live[r] = True
            low[r] = min(available,key=lambda a:tr[r,a,t,0])
            high[r] = max(available,key=lambda a:tr[r,a,t,0])
            lo,hi = tr[r,low[r]],tr[r,high[r]]
            vals = actions[7+masks[r,keep]%8,r]
            np.testing.assert_array_equal(vals[:2],[lo[t,0],hi[t,0]])
            gain = vals[2]-vals[3]
            risk[r] = high[r] if gain>0 else (low[r] if gain<0 else keep)
            row = pairs.loc[(*key,day[r],member[r])]
            np.testing.assert_array_equal(tr[r,int(row.low_rank)],lo)
            np.testing.assert_array_equal(tr[r,int(row.high_rank)],hi)
            assert row.step==t and row.prefix==prefix[r] and row.high==(tr[r,risk[r],t,0]==hi[t,0])
            np.testing.assert_allclose(row.risk_gain,gain,rtol=0,atol=1e-10)
            for stop,name in ((t+4,"hour"),(120,"morning")):
                vals = prior.costs(np.stack([lo[t:stop],hi[t:stop]]),stop-t)
                np.testing.assert_allclose(vals[1]-vals[0],row[[f"{name}_{s}" for s in COLS]].to_numpy(float),atol=1e-8,rtol=0)
            seen += 1
        for end in (95,120):
            base = prior.costs(off,end).mean(axis=0)
            low_cost = prior.costs(tr[rr,low],end)
            high_cost = prior.costs(tr[rr,high],end)
            sums = dict(low=low_cost.sum(axis=0),high=high_cost.sum(axis=0),
                        original=prior.costs(tr[rr,selected],end).sum(axis=0),risk=prior.costs(tr[rr,risk],end).sum(axis=0))
            sums["matched"] = sums["low"].copy()
            for d,p in set(zip(day,prefix)):
                idx = np.flatnonzero((day==d)&(prefix==p)&live)
                if len(idx):
                    # Rank duplicates can encode identical physical histories.
                    count = sum(np.array_equal(tr[i,risk[i]],tr[i,high[i]]) for i in idx)
                    sums["matched"] += (high_cost[idx]-low_cost[idx]).sum(axis=0)*count/len(idx)
            for name,total in sums.items():
                delta = total/len(rr)-base
                saving = -100*delta[0]/base[0]
                row = metrics.loc[(*key,name,end)]
                np.testing.assert_allclose(row[[*COLS,"saving"]].to_numpy(float),np.r_[delta,saving],atol=1e-8,rtol=0)
                assert row.half == (saving>=.5-1e-9 and (delta[1:]<=np.array([0,0,.05])+1e-9).all())
    assert seen==len(pairs) and pairs.index.is_unique and len(metrics)==200
    print(f"Verified {seen} physical action pairs and {len(metrics)} endpoint results")


if __name__=="__main__":
    run(Path(sys.argv[1]))
