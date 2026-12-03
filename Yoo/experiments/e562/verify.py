"""Rebuild both endpoint metrics and local price diagnostics from the archived physics."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prices import METHODS, PROJECT, rp


def physical(trace):
    air,nh,do = trace.transpose(2,0,1)
    return np.stack((.25*air.sum(1),15*(nh>4).sum(1),15*(do>2).sum(1),nh.mean(1)),axis=1)


def verify(root,seed):
    folder = root/PROJECT/f"s{seed}"
    events = pd.read_csv(folder/"events.csv")
    decisions = pd.read_csv(folder/"decisions.csv")
    results = pd.read_csv(folder/"metrics.csv")
    opportunity = []
    study = rp.first.pi.HistoricalStudy(seed,root/rp.first.PROJECT)
    for stage in ("fit","check"):
        for world in rp.WORLDS:
            case,menu,_ = rp.available.add_direction(root,study,seed,stage,world)
            keys = list(zip(case[0],case[1]))
            index = {key:i for i,key in enumerate(keys)}
            rr = np.arange(len(keys))
            for method in METHODS:
                q = decisions.query("stage==@stage and world==@world and method==@method")
                q = q.set_index(["day","member"]).reindex(keys,fill_value=0)
                final = menu[q.replan.to_numpy(int),rr]
                trace = case[5][final,rr]
                expected = results.query("stage==@stage and world==@world and method==@method").set_index("end")
                for end in (95,120):
                    zero = physical(case[6][:,:end])
                    diff = (physical(trace[:,:end])-zero).mean(0)
                    observed = np.r_[-100*diff[0]/zero[:,0].mean(),diff]
                    np.testing.assert_allclose(expected.loc[end,["saving","air","nh","do","mean_nh"]].to_numpy(float),observed,rtol=0,atol=1e-8)
                    passed = observed[0]>=.5-1e-9 and (diff[1:]<=np.array([0.,0.,.05])+1e-9).all()
                    assert bool(expected.loc[end,"half"])==passed
                subset = events.query("stage==@stage and world==@world and method==@method")
                last = subset[subset.slot==2]
                lr = np.array([index[k] for k in zip(last.day,last.member)])
                labels = 3*(last.label.to_numpy(int)//3)[:,None]+np.arange(3)
                baseline = case[5][menu[labels[:,0],lr],lr]
                extra = []
                for f in range(3):
                    candidate = case[5][menu[labels[:,f],lr],lr]
                    diff = physical(candidate)-physical(baseline)
                    more = (diff[:,0]>1e-8)|((physical(candidate[:,:95])-physical(baseline[:,:95]))[:,0]>1e-8)
                    extra.append(more&((diff[:,1]<0)|(diff[:,2]<0)))
                options = np.stack(extra,axis=1)
                selected = options[np.arange(len(lr)),last.label.to_numpy(int)%3]
                np.testing.assert_array_equal(selected,((last.air95>1e-8)|(last.air120>1e-8))&((last.nh120<0)|(last.do120<0)))
                opportunity.append(dict(seed=seed,stage=stage,world=world,method=method,rows=len(lr),
                                        available=int(options.any(1).sum()),selected=int(selected.sum())))
                rows = np.array([index[k] for k in zip(subset.day,subset.member)])
                tr = case[5][menu[subset.label.to_numpy(int),rows],rows]
                base = case[5][menu[subset.base.to_numpy(int),rows],rows]
                due = 15+6*((case[2][rows]-1)//3)+subset.slot.to_numpy()
                er = np.arange(len(rows))
                np.testing.assert_allclose(subset.physical_change,tr[er,due,0]-base[er,due,0],rtol=0,atol=1e-8)
                diff = physical(tr)-physical(base)
                np.testing.assert_allclose(subset[["air120","nh120","do120"]],diff[:,:3],rtol=0,atol=1e-8)
    print(seed,"metrics and local physical exchanges reproduced",flush=True)
    return pd.DataFrame(opportunity)


if __name__=="__main__":
    tables = [verify(Path(sys.argv[1]),seed) for seed in map(int,sys.argv[2:] or range(10,15))]
    if len(sys.argv)==2:
        pd.concat(tables).to_csv(Path(__file__).with_name("terminal_opportunities.csv"),index=False)
