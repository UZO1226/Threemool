"""Recompute the expected physical totals from raw trajectories before averaging."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METHODS = ("rank","constant","random")
SIZES = (1,3,5,11)


def measures(trace):
    flow,nh,do = np.moveaxis(trace,-1,0)
    return np.stack((flow.sum(-1)*.25,(nh>4).sum(-1)*15.,(do>2).sum(-1)*15.,nh.mean(-1)),axis=-1)


def verify(root, check_live):
    table = pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","method","k","endpoint"])
    hashes = []
    for seed in range(10,15):
        folder = f"s{seed}"
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                name = f"{stage}_{world}.npz"
                dest = root/"e462_ranked_flow_candidates"/folder/name
                with np.load(dest) as selection, np.load(root/"e416_four_flow_choices"/folder/name) as branches, np.load(
                        root/"e438_robust_flow_allocation"/folder/name) as tails, np.load(
                        root/"e325_overnight"/folder/stage/world/"neutral.npz") as original:
                    for source in (branches,tails,original):
                        for key in ("day","member"):
                            np.testing.assert_array_equal(source[key],selection[key])
                    ids, weights = selection["masks"], selection["weights"]
                    np.testing.assert_array_equal(ids,tails["masks"])
                    paths = branches["paths"][ids]
                    neutral = np.stack([original[k] for k in ("air","nh4","max_do")],axis=-1)
                    if check_live:
                        for i,method in enumerate(METHODS[:2]):
                            with np.load(root/"e461_observed_flow_ranking"/folder/f"{stage}_{world}_{method}.npz") as actual:
                                chosen = np.argmax(weights[:,i,0],axis=-1)
                                np.testing.assert_array_equal(actual["mask"],ids[chosen])
                                np.testing.assert_array_equal(actual["trace"],paths[chosen,np.arange(len(chosen))])
                    for end in ("day","carry","nh4","water"):
                        if end in ("day","carry"):
                            n = 95 if end=="day" else 120
                            treated, ref = paths[:,:,:n],neutral[:,:n]
                        else:
                            treated = np.concatenate((paths[:,:,:96],tails[end]),axis=2)
                            ref = np.concatenate((neutral[:,:96],tails["neutral_"+end]),axis=1)
                        physical = measures(treated).swapaxes(0,1)
                        base = measures(ref).mean(0)
                        for i,method in enumerate(METHODS):
                            for j,k in enumerate(SIZES):
                                probs = weights[:,i,j]
                                expected = (probs[...,None]*physical).sum(axis=1).mean(0)
                                diff = expected-base
                                pct = -100*diff[0]/base[0]
                                r = table.loc[seed,stage,world,method,k,end]
                                np.testing.assert_allclose([*diff,pct], r[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),
                                                           rtol=0,atol=1e-8)
                                safe = (diff[1:]<=np.array([0,0,.05])+1e-9).all()
                                assert safe==r.safe and (safe and pct>=.5-1e-9)==r.half
                hashes.append(f"{hashlib.sha256(dest.read_bytes()).hexdigest()}  {folder}/{name}")
    (HERE/"choices.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--check-live",action="store_true")
    args = parser.parse_args()
    verify(args.root,args.check_live)
