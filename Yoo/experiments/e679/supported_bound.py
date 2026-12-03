"""Enumerate all physical changes inside the observed donor eligibility stratum."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from expanded import HERE,KEY,nearby
from first_tables import solve


def enumerate_assignments(cost, menu, original, active):
    rows = np.arange(len(original))
    arms = np.broadcast_to(original[:,None],menu.shape).copy()
    arms[active] = menu[active]
    fixed = cost[rows[~active],original[~active]].sum(axis=0)
    variants = []
    choices = []
    active_rows = rows[active]
    for r in active_rows:
        endpoint,ix = np.unique(cost[r,arms[r]],axis=0,return_index=True)
        assert len(ix)<=4
        variants.append(endpoint)
        choices.append(arms[r,ix])
    limit = nearby.policy.LIMIT
    totals = fixed[None].copy()
    for values in variants:
        totals = (totals[:,None]+values[None]).reshape(-1,2,4)
    passed = (totals<=limit+1e-9).all(axis=(1,2))
    solver = solve(cost[rows[:,None],arms].reshape(len(original),arms.shape[1],8))
    assert passed.any()==(solver is not None)
    minimum = totals.min(axis=0)
    if not passed.any():
        return len(totals),0,None,minimum
    index = int(np.flatnonzero(passed)[0])
    assignment = original.copy()
    if choices:
        selection = np.unravel_index(index,tuple(map(len,choices)))
        assignment[active_rows] = [ids[j] for ids,j in zip(choices,selection)]
    rebuilt = cost[rows,assignment].sum(axis=0)
    np.testing.assert_allclose(rebuilt,totals[index],rtol=0,atol=1e-10)
    return len(totals),int(passed.sum()),assignment,minimum


def run(root,pilot):
    b,_,experts = nearby.load(root)
    native = pd.read_csv(HERE.parent/"e674/decisions.csv").query("mode=='sensor'").set_index(KEY)
    metric = pd.read_csv(HERE.parent/"e674/metrics.csv").query("mode=='sensor' and control=='policy'")
    metric = metric.set_index(nearby.policy.KEY+["end"])
    results,witness,minima = [],[],[]
    for key,r in b.frame.groupby(nearby.policy.KEY).indices.items():
        seed,stage,world = key
        if pilot and seed!=11:
            continue
        local = b.frame.iloc[r]
        original = native.loc[pd.MultiIndex.from_frame(local[KEY])].arm.to_numpy()
        rows = np.arange(len(r))
        cost = b.delta[r].copy()/len(r)
        cost[...,0] *= 100/b.base[r,:,0].mean(axis=0)
        vals = cost[rows,original].sum(axis=0)
        for t,end in enumerate(nearby.ENDS):
            ref = metric.loc[(*key,end)]
            np.testing.assert_allclose(vals[t],[-ref.saving,ref.nh,ref["do"],ref.mean_nh],atol=1e-10,rtol=0)
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            np.testing.assert_array_equal(f["day"],local.day)
            np.testing.assert_array_equal(f["member"],local.member)
            width = f["actions"][:2,:,[0,1]]
            eligible = (f["code"]>0) & (width[:,:,0]==width[:,:,1]).all(axis=0)
        for mode,menu in (("experts",experts[r]),("all",np.tile(np.arange(12),(len(r),1)))):
            n,passed,assignment,minimum = enumerate_assignments(cost,menu,original,eligible)
            tag = dict(zip(nearby.policy.KEY,key))|dict(mode=mode)
            results.append(tag|dict(eligible=eligible.sum(),assignments=n,passing=passed,possible=passed>0))
            for j,end in enumerate(nearby.ENDS):
                minima.append(tag|dict(end=end,best_saving=-minimum[j,0],min_nh=minimum[j,1],
                                       min_do=minimum[j,2],min_mean_nh=minimum[j,3]))
            if assignment is not None:
                for i in np.flatnonzero(eligible):
                    witness.append(tag|dict(day=local.day.iat[i],member=local.member.iat[i],
                                            original=original[i],arm=assignment[i]))
    result = pd.DataFrame(results)
    table = result.groupby(["mode","seed","stage"]).possible.all().unstack("stage")
    table["both"] = table.fit & table.check
    print(table.groupby("mode").sum().to_string(),flush=True)
    if not pilot:
        for name,data in (("supported_bounds",result),("supported_minima",pd.DataFrame(minima)),
                          ("supported_seeds",table.reset_index()),("supported_witness",pd.DataFrame(witness))):
            data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    run(a.root,a.pilot)
