"""Integrate paired raw control trajectories and reproduce the original six fit failures."""
from pathlib import Path

import numpy as np
import pandas as pd

from contexts import PROJECT,prior,reached,sources
from check_history import physical

HERE = Path(__file__).resolve().parent


def verify(root,decisions,metrics):
    keys = prior.nearby.policy.KEY
    fields = list(prior.nearby.FIELDS)
    table = metrics.set_index(keys+["mode","control","end"])
    groups = decisions.groupby(keys)
    logs = reached.logs()
    repaired = []
    recorded = pd.read_csv(HERE.parent/"e330/six_conditions.csv").set_index(["seed","world"])
    for key,g in groups:
        seed,stage,world = key
        day,member,_,_,off,release,_ = sources(root,key,logs)
        with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            paths = np.stack((release,f["traces"]),axis=1).reshape(12,*off.shape)
        ids = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
        rr = np.arange(len(day))
        for mode,sub in g.groupby("mode"):
            arms = sub.set_index(["day","member"]).loc[ids,"arm"].to_numpy()
            for end in prior.nearby.ENDS:
                raw = physical(paths,end)
                baseline = physical(off,end).mean(axis=0)
                actual = raw[arms,rr].mean(axis=0)
                # For each row use every terminal decision made at the same date and reached branch.
                matched = []
                for i in rr:
                    pool = (day==day[i]) & (arms//2==arms[i]//2)
                    alternatives = 2*(arms[i]//2)+arms[pool]%2
                    matched.append(raw[alternatives,i].mean(axis=0))
                for control,outcome in (("policy",actual),("matched",np.mean(matched,axis=0))):
                    delta = outcome-baseline
                    saved = -100*delta[0]/baseline[0]
                    result = table.loc[(*key,mode,control,end)]
                    np.testing.assert_allclose(result[fields+["saving"]].to_numpy(float),np.r_[delta,saved],
                                               atol=1e-7,rtol=0)
                    half = saved>=.5-1e-9 and (delta[1:]<=prior.nearby.policy.LIMIT[1:]+1e-9).all()
                    assert result.half==half
                    if (seed,world) in recorded.index and stage=="fit" and end==120 and control=="policy":
                        old = recorded.loc[seed,world]
                        repaired.append(dict(seed=seed,world=world,mode=mode,old_saving=old.prior_pct,
                            old_nh=old.prior_nh,saving=saved,nh=delta[1],do=delta[2],mean_nh=delta[3],
                            air_nh_repaired=saved>1e-9 and delta[1]<=1e-9,half=half))
    six = pd.DataFrame(repaired)
    assert six.groupby("mode").size().eq(6).all()
    return six
