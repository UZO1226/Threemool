"""Check published physical metrics directly against archived branch sequences."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e438"))
from certificate import physical


def run(root, report=HERE, directory="e456_physical_target_information", anchored=True):
    table=pd.read_csv(report/"metrics.csv").set_index(["seed","stage","world"]+(["anchor"] if anchored else [])+["bits","endpoint"])
    for seed in range(10,15):
        folder=f"s{seed}"
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                with np.load(root/directory/folder/f"{stage}_{world}.npz") as selected,np.load(
                        root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as branches,np.load(
                        root/"e325_overnight"/folder/stage/world/"neutral.npz") as baseline,np.load(
                        root/"e438_robust_flow_allocation"/folder/f"{stage}_{world}.npz") as tails:
                    for key in ("day","member"):
                        for source in (branches,baseline,tails):
                            np.testing.assert_array_equal(source[key],selected[key])
                    raw=branches["paths"]
                    neutral=np.stack([baseline[k] for k in ("air","nh4","max_do")],axis=-1)
                    masks=selected["masks"]
                    rows=np.arange(len(neutral))
                    for end in ("day","carry","nh4","water"):
                        corrected=end in ("nh4","water")
                        n=95 if end=="day" else 120
                        ref=np.concatenate((neutral[:,:96],tails["neutral_"+end]),axis=1) if corrected else neutral[:,:n]
                        tail=tails[end] if corrected else None
                        base=physical(ref).mean(0)
                        groups=zip((("estimate",),("true",)),masks) if anchored else [((),masks)]
                        for prefix,combos in groups:
                            for bits,ids in enumerate(combos):
                                path=raw[ids,rows]
                                if corrected:
                                    indices=np.searchsorted(tails["masks"],ids)
                                    path=np.concatenate((path[:,:96],tail[indices,rows]),axis=1)
                                diff=physical(path[:,:n]).mean(0)-base
                                rec=table.loc[(seed,stage,world,*prefix,bits,end)]
                                np.testing.assert_allclose([*diff,-100*diff[0]/base[0]],rec[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),
                                                           rtol=0,atol=1e-8)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
