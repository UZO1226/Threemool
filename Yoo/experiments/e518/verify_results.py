"""Validate the transferred baseline, the paired labels and the unchanged second decision."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e500"))
from verify import verify

METHODS=("flex","paired","calendar","supply","sensors")
PROJECT="e518_paired_continuation_contrast"


def audit(root,seed):
    folder=f"s{seed}"
    src=root/PROJECT/folder
    previous=root/"e516_feasible_continuations"/folder
    keys=["stage","world","day","member"]
    recorded=pd.read_csv(src/"contrasts.csv").set_index(["method",*keys]).sort_index()
    log=pd.read_csv(src/"decisions.csv").set_index(["method",*keys]).sort_index()
    prior=pd.read_csv(previous/"forecasts.csv").pivot(index=keys,columns="h",values="event").astype(int)
    target=(prior[1]-prior[0]).sort_index()
    reference=log.loc["flex"]
    for stage in ("fit","check"):
        for world in ("raw","refit"):
            file=f"{stage}_{world}_flex.npz"
            with np.load(previous/file) as p,np.load(src/file) as ours:
                for name in ("day","member","trace","mask"):
                    np.testing.assert_array_equal(ours[name],p[name])
    for method in METHODS:
        decisions=log.loc[method]
        np.testing.assert_array_equal(reference.index,decisions.index)
        np.testing.assert_array_equal(reference[["parent","original","frozen","neighbors"]],
                                      decisions[["parent","original","frozen","neighbors"]])
        scores=recorded.loc[method]
        np.testing.assert_array_equal(target.index,scores.index)
        np.testing.assert_array_equal(target,scores.target)
        active=decisions.loc[scores.index]
        np.testing.assert_array_equal(scores.high,(active.at45.to_numpy(int)>>1)&1)
        np.testing.assert_array_equal(scores.correct,(scores.target!=0) & (scores.high==(scores.target>0)))
        assert (scores[["raw","refit"]].abs()<=1+1e-10).all().all()
        if method!="flex":
            low=np.maximum(0,scores[["raw","refit"]].max(axis=1))
            high=np.maximum(0,-scores[["raw","refit"]].min(axis=1))
            default=(active.frozen.to_numpy(int)>>1)&1
            np.testing.assert_array_equal(scores.high,np.where((low-high).abs()<=1e-12,default,high<low))
        for other in METHODS[:METHODS.index(method)]:
            old=log.loc[other]
            shared=(old.at45%4)==(decisions.at45%4)
            np.testing.assert_array_equal(old.chosen[shared],decisions.chosen[shared])
    print(seed,"source branches, directions, paired labels and common 60-minute rule verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.seed is None:
        verify(a.root,HERE,PROJECT,METHODS,tuple(("flex",m) for m in METHODS[1:]))
    for seed in ([a.seed] if a.seed is not None else range(10,15)):
        audit(a.root,seed)
