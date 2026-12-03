"""Verify frozen coefficients, decisions and water and air totals from raw episodes."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("physical_totals",HERE.parent/"e462"/"verify.py")
raw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(raw)


def inputs(branch):
    active = np.flatnonzero(branch["code"])
    t = 14+6*((branch["code"][active]-1)//3)
    recent = branch["paths"][0,active[:,None],t[:,None]+np.arange(-3,0)]
    water = recent[:,:,1:].astype("float32").astype(float)
    flow = branch["actions"][0,active,:2]
    x = np.column_stack((water[:,-1]-water[:,0],.25*recent[:,-2:,0].sum(axis=1),water[:,-1],flow[:,1]-flow[:,0],t,flow))
    return active,x


def verify(root):
    table = pd.read_csv(HERE/"metrics.csv").set_index(["seed","source","stage","world","method","execution","endpoint"])
    hashes = []
    for seed in range(10,15):
        s = f"s{seed}"
        folder = root/"e464_locked_period_policy"/s
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                name = f"{stage}_{world}.npz"
                with np.load(root/"e416_four_flow_choices"/s/name) as branch, np.load(
                        root/"e438_robust_flow_allocation"/s/name) as tails, np.load(
                        root/"e325_overnight"/s/stage/world/"neutral.npz") as base:
                    active,x = inputs(branch)
                    paths = branch["paths"][tails["masks"]]
                    off = np.stack([base[k] for k in ("air","nh4","max_do")],axis=-1)
                    ends = {}
                    for end in ("day","carry","nh4","water"):
                        if end in ("day","carry"):
                            n = 95 if end=="day" else 120
                            a,b = paths[:,:,:n],off[:,:n]
                        else:
                            a = np.concatenate((paths[:,:,:96],tails[end]),axis=2)
                            b = np.concatenate((off[:,:96],tails["neutral_"+end]),axis=1)
                        ends[end] = raw.measures(a),raw.measures(b).mean(0)
                    for source in ("fit","check"):
                        for method in ("period","constant","path"):
                            prefix = f"{source}_{method}"
                            with np.load(folder/f"{prefix}_fit.npz") as model, np.load(folder/f"{prefix}_{name}") as saved:
                                for key in ("day","member"):
                                    for obj in (branch,tails,base):
                                        np.testing.assert_array_equal(saved[key],obj[key])
                                z = (x-model["center"])/model["scale"]
                                coef = model["coef"]
                                score = (z[:,:len(coef)-1]@coef[1:])+coef[0]
                                weight = np.exp(score-score.max(axis=1,keepdims=True))
                                prob = np.zeros_like(saved["prob"])
                                prob[:,0] = 1
                                prob[active] = weight/weight.sum(axis=1,keepdims=True)
                                np.testing.assert_allclose(prob,saved["prob"],rtol=0,atol=1e-12)
                                ids = prob.argmax(axis=1)
                                np.testing.assert_array_equal(tails["masks"][ids],saved["mask"])
                            for end,(cost,ref) in ends.items():
                                hard = cost[ids,np.arange(len(ids))].mean(0)
                                soft = np.einsum("nk,knc->c",prob,cost)/len(ids)
                                for execution,metric in (("hard",hard),("mixture",soft)):
                                    d = metric-ref
                                    pct = -100*d[0]/ref[0]
                                    r = table.loc[seed,source,stage,world,method,execution,end]
                                    np.testing.assert_allclose([*d,pct],r[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),
                                                               atol=1e-8,rtol=0)
                                    safe = (d[1:]<=np.array([0,0,.05])+1e-9).all()
                                    assert safe==r.safe and r.half==(safe and pct>=.5-1e-9)
        for path in sorted(folder.glob("*.npz")):
            hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {s}/{path.name}")
    assert len(hashes)==150
    (HERE/"rules_and_choices.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
