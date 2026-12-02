"""Recompute policy scores from saved route choices and unaggregated trajectories."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e438"))
from certificate import physical


def verify(root, report=HERE, project="e450_one_step_oracle_inputs", comparisons=None):
    if comparisons is None:
        comparisons={"immediate_changed":("immediate","forecast"),"added_to_neighbors":("both","neighbors")}
    table=pd.read_csv(report/"metrics.csv").set_index(["seed","stage","world","mode","endpoint"])
    results,hashes=[],[]
    for seed in range(10,15):
        folder=f"s{seed}"
        file=root/project/folder/"choices.csv"
        decisions=pd.read_csv(file)
        hashes.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {folder}/choices.csv")
        for (stage,world),group in decisions.groupby(["stage","world"]):
            with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as routes,np.load(
                    root/"e325_overnight"/folder/stage/world/"neutral.npz") as neutral,np.load(
                    root/"e438_robust_flow_allocation"/folder/f"{stage}_{world}.npz") as tail:
                masks=group.pivot(index=["day","member"],columns="mode",values="mask").loc[
                    list(zip(routes["day"],routes["member"]))]
                n=len(masks)
                branches=routes["paths"]
                base=np.stack([neutral[k] for k in ("air","nh4","max_do")],axis=-1)
                np.testing.assert_array_equal(neutral["day"],routes["day"])
                np.testing.assert_array_equal(neutral["member"],routes["member"])
                for mode in masks:
                    chosen=masks[mode].to_numpy()
                    indices=np.searchsorted(tail["masks"],chosen)
                    path=branches[chosen,np.arange(n)]
                    for end in ("day","carry","nh4","water"):
                        if end in ("day","carry"):
                            steps=95 if end=="day" else 120
                            a,b=path[:,:steps],base[:,:steps]
                        else:
                            a=np.concatenate((path[:,:96],tail[end][indices,np.arange(n)]),axis=1)
                            b=np.concatenate((base[:,:96],tail[f"neutral_{end}"]),axis=1)
                        delta=(physical(a)-physical(b)).mean(0)
                        base_air=physical(b)[:,0].mean()
                        prior=table.loc[seed,stage,world,mode,end]
                        np.testing.assert_allclose([*delta,-100*delta[0]/base_air],
                                                   prior[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),
                                                   atol=1e-8,rtol=0)
                counts={label:int((masks[left]!=masks[right]).sum()) for label,(left,right) in comparisons.items()}
                results.append(dict(seed=seed,stage=stage,world=world,**counts))
    filename="immediate_changes.csv" if report==HERE else "choice_changes.csv"
    pd.DataFrame(results).to_csv(report/filename,index=False)
    (report/"choices.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
