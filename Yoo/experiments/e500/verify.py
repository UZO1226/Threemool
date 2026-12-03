"""Reconstruct the committed first action and both endpoint scores from the saved archives."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT="e500_replan_after_first_delivery"
METHODS=("unchanged","prior","forecast","observed","innovation")


def integrate(trace,end):
    a,n,o=trace[:,:end].transpose(2,0,1)
    return np.array([.25*a.sum(),15*(n>4).sum(),15*(o>2).sum(),n.sum()/end])/len(trace)


COMPARISONS = (("forecast","observed"),("forecast","innovation"),("prior","observed"),("observed","innovation"))


def verify(root, here=HERE, project=PROJECT, methods=METHODS, pairs=COMPARISONS):
    summary=pd.read_csv(here/"metrics.csv").set_index(["seed","stage","world","method","end"])
    decisions=pd.read_csv(here/"decisions.csv").set_index(["seed","stage","world","method"]).sort_index()
    comparisons=[]
    for seed in range(10,15):
        folder=f"s{seed}"
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                name=f"{stage}_{world}"
                with np.load(root/"e416_four_flow_choices"/folder/f"{name}.npz") as f:
                    day,member,code,paths=(f[k] for k in ("day","member","code","paths"))
                with np.load(root/"e496_cross_policy_costs"/folder/f"{name}_close.npz") as f:
                    parent,base=f["trace"],f["mask"]
                with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
                    for k,v in (("day",day),("member",member)):
                        np.testing.assert_array_equal(f[k],v)
                    neutral=np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
                rows=np.arange(len(day))
                active=rows[code>0]
                step=15+6*((code[active]-1)//3)
                saved={}
                for method in methods:
                    with np.load(root/project/folder/f"{name}_{method}.npz") as f:
                        picks,trace=f["mask"],f["trace"]
                        np.testing.assert_array_equal(f["day"],day)
                        np.testing.assert_array_equal(f["member"],member)
                    np.testing.assert_array_equal(trace,paths[picks,rows])
                    np.testing.assert_array_equal(picks%2,base%2)
                    np.testing.assert_array_equal(trace[code==0],parent[code==0])
                    if method!="unchanged":
                        d=decisions.loc[seed,stage,world,method].sort_values(["day","member"])
                        np.testing.assert_array_equal(d[["day","member"]].to_numpy(),np.column_stack((day[active],member[active].astype(object))))
                        for k,v in (("original",base[active]),("chosen",picks[active]),("step",step)):
                            np.testing.assert_array_equal(d[k],v)
                        assert (d.loc[d.neighbors==0,"original"]==d.loc[d.neighbors==0,"chosen"]).all()
                    else:
                        np.testing.assert_array_equal(trace,parent)
                    for r,t in zip(active,step):
                        np.testing.assert_array_equal(trace[r,:t],parent[r,:t])
                    for end in (95,120):
                        base_cost=integrate(neutral,end)
                        diff=integrate(trace,end)-base_cost
                        pct=-100*diff[0]/base_cost[0]
                        record=summary.loc[seed,stage,world,method,end]
                        np.testing.assert_allclose([*diff,pct],record[["air","nh","do","mean_nh","saving_pct"]].to_numpy(float),atol=1e-8,rtol=0)
                        assert record.half==((diff[1:]<=np.array([0.,0.,.05])+1e-9).all() and pct>=.5-1e-9)
                    saved[method]=picks,trace
                for first,second in pairs:
                    a,b=saved[first],saved[second]
                    mask=a[0]!=b[0]
                    changed=(a[1]!=b[1]).any(axis=(1,2))
                    assert (~changed|mask).all()
                    comparisons.append(dict(seed=seed,stage=stage,world=world,first=first,second=second,
                                            masks=int(mask.sum()),paths=int(changed.sum())))
    pd.DataFrame(comparisons).to_csv(here/"comparisons.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
