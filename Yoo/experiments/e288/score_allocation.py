"""Recompute all budgeted decisions from saved sensor readings and score the plant trajectories."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax

from allocation import MODES, PROJECT, STAGES, WORLDS, apportion
from profile_results import PROFILE_PROJECT, report


def reference_values(scores, clock):
    @lru_cache(None)
    def value(left):
        if sum(left) == 0:
            return 0.
        t=len(scores)-sum(left)
        sample=scores[t]
        if clock:
            sample=sample.mean(axis=0,keepdims=True)
        choices=[]
        for j,n in enumerate(left):
            if n:
                after=list(left)
                after[j]-=1
                choices.append(sample[:,j]+value(tuple(after)))
        return np.max(np.stack(choices),axis=0).mean()
    return value


def audit(root,seed,stages,worlds):
    old=root/PROFILE_PROJECT/f"s{seed}"
    d=root/PROJECT/f"s{seed}"
    with np.load(d/"calibration.npz") as f:
        scores,quota=f["scores"],f["quota"]
        original=np.concatenate([np.load(old/"fit"/w/"soft_raw.npz")["profile"] for w in WORLDS])
        np.testing.assert_array_equal(f["profiles"],original)
        np.testing.assert_array_equal(scores.argmax(axis=2).T,original)
        np.testing.assert_array_equal(apportion(original),quota)
    with np.load(old/"head_soft_raw.npz") as f:
        mu,sd,weights=f["mu"],f["sd"],f["matrix"]
    lookup={m:reference_values(scores,m=="clock") for m in ("clock","opportunity")}
    for stage in stages:
        for world in worlds:
            for mode in MODES:
                with np.load(d/stage/world/f"{mode}.npz") as a:
                    np.testing.assert_array_equal(a["quota"],quota)
                    obs,ids=a["decision_obs"],a["profile"]
                assert obs.shape==(*ids.shape,len(mu)) and ids.shape[1]==7
                counts=np.stack([(ids==j).sum(axis=1) for j in range(4)],axis=1)
                np.testing.assert_array_equal(counts,np.broadcast_to(quota,counts.shape))
                left=np.tile(quota,(len(obs),1))
                for t in range(7):
                    current=softmax(((obs[:,t].astype(float)-mu)/sd)@weights[:-1]+weights[-1],axis=1)
                    if mode=="clock":
                        current=np.broadcast_to(scores[t].mean(axis=0),current.shape)
                    q=np.full(current.shape,-np.inf)
                    for i,remaining in enumerate(left.tolist()):
                        for j,n in enumerate(remaining):
                            if n:
                                after=remaining.copy()
                                after[j]-=1
                                future=lookup[mode](tuple(after)) if mode in lookup else 0.
                                q[i,j]=current[i,j]+future
                    np.testing.assert_array_equal(q.argmax(axis=1),ids[:,t])
                    left[np.arange(len(ids)),ids[:,t]]-=1


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--stage",choices=STAGES)
    p.add_argument("--world",choices=WORLDS)
    a=p.parse_args()
    seeds=[a.seed] if a.seed is not None else list(range(10,15))
    stages=[a.stage] if a.stage else STAGES
    worlds=[a.world] if a.world else WORLDS
    for seed in seeds:
        audit(a.root,seed,stages,worlds)
    sources={mode:PROJECT for mode in MODES}
    sources["soft_raw"]=PROFILE_PROJECT
    report(a.root,seeds,stages,worlds,PROJECT,sources)
