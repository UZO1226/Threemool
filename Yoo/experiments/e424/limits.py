"""Separate endpoint-wise physical floors after comparing additive and actual plans."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import interactions as study


def limits(root):
    records = []
    source = pd.read_csv(study.HERE.parent/"e417"/"floors.csv").query('k==2').set_index(["seed","stage","world"])
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in study.prior.pi.WORLDS:
                c = study.prior.load(root,seed,stage,world)
                cost = study.capacity.contributions(c.paths,c.neutral).swapaxes(0,1)
                for name, values in (("actual",cost),("additive",study.additive(cost))):
                    floors = values[study.MASKS].min(axis=0).sum(axis=0)
                    if name == "actual":
                        old = source.loc[(seed,stage,world)]
                        np.testing.assert_allclose(floors[1,1:3],[old.nh_full,old.full],atol=1e-8,rtol=0)
                    for j,end in enumerate(study.capacity.ENDS):
                        records.append(dict(seed=seed,stage=stage,world=world,end=end,cost=name,
                                            best_saving_pct=-floors[j,0],min_nh=floors[j,1],min_do=floors[j,2],
                                            min_mean_nh4=floors[j,3]))
    return pd.DataFrame(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    limits(p.parse_args().root).to_csv(study.HERE/"endpoint_floors.csv",index=False)
