"""Match auxiliary trajectories to the requested early supply and allowed directions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from contexts import HERE,BOTH,CONTEXTS,prior,native,read

MODES = ("low_full","first_full","requested")
nearby = prior.nearby


def choose(root,pilot,native_only):
    b,cuts,menu = nearby.load(root)
    x,context = native(root,b)
    if native_only:
        print(pd.crosstab(b.frame.stage[b.frame.active],context[b.frame.active]).to_string())
        return
    donors = read(root)
    aug = donors[0].frame
    assert set(aug.day).isdisjoint(b.frame.day)
    frame = pd.concat((b.frame,aug),ignore_index=True)
    n = len(b.frame)
    features = np.concatenate([x]+[d.features for d in donors])
    nd = len(aug)
    log = []
    with np.load(HERE.parent/"e672/iterations.npz") as archive:
        for cut,idx in b.frame.groupby(cuts).indices.items():
            if pilot:
                if cut!="2021-07-26":
                    continue
                idx = idx[b.frame.seed.to_numpy()[idx]==11]
            past = np.flatnonzero(b.frame.stage.eq("fit") &
                                 (pd.to_datetime(b.frame.day)+pd.Timedelta(days=1)<pd.Timestamp(cut)))
            active = past[b.frame.active.to_numpy()[past]]
            routes = (np.full(len(idx),BOTH),3*(context[idx]//3)+BOTH,context[idx])
            choices = None
            if cut+"_rows" in archive:
                choices = prior.expert_choices(b,features,past,active,archive,cut)
                np.testing.assert_array_equal(choices[idx],menu[idx])
            for c in range(len(CONTEXTS)):
                used = np.stack([r==c for r in routes])
                affected = idx[used.any(axis=0)]
                if not len(affected):
                    continue
                ids = np.r_[np.arange(n),np.arange(n+c*nd,n+(c+1)*nd)]
                experts = None if choices is None else choices[ids]
                history = prior.week(b,donors[c],features[ids],cut,past,active,affected,experts,frame,"fixed_scale")
                lookup = {r["row"]:r for r in history}
                for mode,mask in zip(MODES,used):
                    log.extend(lookup[i]|dict(mode=mode,donor_context=c,actual_context=context[i]) for i in idx[mask])
            print(cut,len(idx),"physical evaluation rows",flush=True)
    log = pd.DataFrame(log).join(b.frame[prior.KEY+["active"]],on="row")
    assert not log.duplicated(["mode","row"]).any()
    log["arm"] = menu[log.row,log.expert]
    for method,g in log.groupby("mode"):
        if method=="requested":
            np.testing.assert_array_equal(g.actual_context,g.donor_context)
        if method=="first_full":
            np.testing.assert_array_equal(g.actual_context//3,g.donor_context//3)
        if method!="requested":
            assert (g.donor_context%3==BOTH).all()
    score = nearby.score(b,log,menu)
    seeds = score.groupby(["mode","control","seed","stage"]).half.all().unstack("stage")
    if not pilot:
        seeds["both"] = seeds.fit & seeds.check
    print(seeds.groupby(["mode","control"]).sum().to_string(),flush=True)
    if not pilot:
        for name,data in (("decisions",log.drop(columns="row")),("metrics",score),("by_seed",seeds.reset_index())):
            data.to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--native-only",action="store_true")
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    choose(a.root,a.pilot,a.native_only)
