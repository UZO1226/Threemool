"""Check whether scoring candidates on the live state perturbs either archived control."""
import argparse
from pathlib import Path

import numpy as np

from meter import HistoricalStudy, KEYS, PROJECT, WORLDS, simulate


def verify(root):
    study=HistoricalStudy(10,root/PROJECT)
    for world in WORLDS:
        source=root/"e325_overnight/s10/fit"/world
        with np.load(source/"interleaved.npz") as f:
            codes=f["code"]
        for arm,file in (("both","interleaved"),("neutral","neutral")):
            trace,_=simulate(study,world,study.dates["fit"],codes,arm)
            with np.load(source/(file+".npz")) as f:
                np.testing.assert_array_equal(trace,np.stack([f[k] for k in KEYS],axis=-1))
            print(world,arm,trace.shape,"matched",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
