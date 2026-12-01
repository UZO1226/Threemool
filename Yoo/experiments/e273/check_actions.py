"""Measure actual pre-clip mean changes over the same raw plant observations used for the KL cap."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from occupancy import HistoricalStudy, PAIRS, SIGMA, WORLDS
from update import Direction


@torch.no_grad()
def audit(sample_out, out, seed):
    source, folder = sample_out/f"s{seed}",out/f"s{seed}"
    study = HistoricalStudy(seed,out)
    geometry = pd.read_csv(folder/"geometry.csv").set_index("method")
    roots = {"reference":source/"full","rescaled":folder/"rescaled","reoptimized":folder/"reoptimized"}
    for method,root in roots.items():
        with np.load(root/"direction.npz") as f:
            head = Direction(study.head,f["weight_delta"],f["bias_delta"])
        for world in WORLDS:
            squares = 0.
            count = 0
            for pair in range(PAIRS):
                with np.load(source/f"{world}_pair{pair}.npz") as f:
                    obs = f["observations"]
                x = study.agent._t(study.agent.obs_normalizer(obs.reshape(-1,obs.shape[-1])))
                head.set([0.,0.,0.])
                old = study.agent.dist(x).mean.detach().numpy().astype(float)
                head.set([1.,0.,0.])
                new = study.agent.dist(x).mean.detach().numpy()
                squares += np.sum((new-old)**2)
                count += len(x)
            rms = np.sqrt(squares/count)
            np.testing.assert_allclose(rms,geometry.loc[method,f"{world}_rms"],atol=1.5e-6,rtol=1e-5)
            if method != "reference":
                assert rms <= SIGMA + 1.5e-6
            head.set([0.,0.,0.])
            print(seed,method,world,count,rms,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int)
    a=p.parse_args()
    audit(a.source,a.out,a.seed)
