"""Check the executed controller and the independently computed random-policy expectation."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e449"))
from verify import check

spec = importlib.util.spec_from_file_location("candidate_physics", HERE.parent/"e462"/"verify.py")
physics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physics)
METHODS = ("constant","path","period")
PROJECT = "e463_period_constraint_policy"


def verify(root,project=PROJECT,report_dir=HERE,methods=METHODS):
    check(root,report_dir,project,methods)
    mixture = pd.read_csv(report_dir/"mixture.csv").set_index(["seed","stage","world","method","endpoint"])
    for seed in range(10,15):
        folder = f"s{seed}"
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                prefix = f"{stage}_{world}"
                with np.load(root/"e416_four_flow_choices"/folder/(prefix+".npz")) as branches, np.load(
                        root/"e438_robust_flow_allocation"/folder/(prefix+".npz")) as tails, np.load(
                        root/"e325_overnight"/folder/stage/world/"neutral.npz") as off:
                    neutral = np.stack([off[k] for k in ("air","nh4","max_do")],axis=-1)
                    arrays = branches["paths"][tails["masks"]]
                    for method in methods:
                        base = root/project/folder
                        with np.load(base/f"{prefix}_{method}_probs.npz") as recorded, np.load(base/f"{prefix}_{method}.npz") as chosen:
                            for key in ("day","member"):
                                for source in (off,tails,branches,chosen):
                                    np.testing.assert_array_equal(recorded[key],source[key])
                            probs = recorded["prob"]
                            np.testing.assert_array_equal(tails["masks"],recorded["masks"])
                            np.testing.assert_array_equal(chosen["mask"],tails["masks"][probs.argmax(axis=1)])
                            np.testing.assert_allclose(probs.sum(axis=1),1.,rtol=0,atol=1e-12)
                            assert (probs>=0).all()
                        for endpoint in ("day","carry","nh4","water"):
                            if endpoint in ("day","carry"):
                                n = 95 if endpoint=="day" else 120
                                raw,no = arrays[:,:,:n],neutral[:,:n]
                            else:
                                raw = np.concatenate((arrays[:,:,:96],tails[endpoint]),axis=2)
                                no = np.concatenate((neutral[:,:96],tails["neutral_"+endpoint]),axis=1)
                            reference = physics.measures(no).mean(0)
                            expected = np.einsum("knc,nk->c",physics.measures(raw),probs)/len(no)
                            diff = expected-reference
                            pct = -100*diff[0]/reference[0]
                            r = mixture.loc[seed,stage,world,method,endpoint]
                            np.testing.assert_allclose([*diff,pct],r[["air","nh","do","mean_nh4","saving_pct"]].to_numpy(float),
                                                       atol=1e-8,rtol=0)
                            safe = (diff[1:] <= np.array([0,0,.05])+1e-9).all()
                            assert r.safe==safe and r.half==(safe and pct>=.5-1e-9)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
