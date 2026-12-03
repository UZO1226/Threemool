"""Separate irreversible pre-branch exposure from the best suffix in the observed menu."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ARMS=("original","high_one","high_four","ready_four")


def run(root,seed):
    records=[]
    for stage in ("fit","check"):
        for world in ("raw","refit"):
            folder=f"s{seed}"
            name=f"{stage}_{world}"
            traces=[]
            for method in ARMS:
                with np.load(root/"e488_late_air_feedback"/folder/f"{name}_{method}.npz") as f:
                    traces.append(f["trace"])
                    code=f["code"]
            paths=np.stack(traces)
            changed=(paths!=paths[:1]).any(axis=(0,3))
            first=np.where(changed.any(1),changed.argmax(1),120)
            nominal=np.where(code>0,26+6*((code-1)//3),120)
            assert np.all(first>=nominal)
            clock=np.arange(120)
            with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
                for end in (95,120):
                    for indicator,idx,limit,baseline_key in (("nh",1,4,"nh4"),("do",2,2,"max_do")):
                        reference=(f[baseline_key][:,:end]>limit).sum(1)
                        exceed=paths[:,:,:end,idx]>limit
                        minimum=exceed.sum(2).min(0)
                        parent=exceed[0]
                        before=(parent & (clock[:end]<nominal[:,None])).sum(1)
                        common=(parent & (clock[:end]<first[:,None])).sum(1)
                        assert (before<=common).all() and (common<=minimum).all()
                        for cutoff in (nominal,first):
                            fixed=clock[:end]<cutoff[:,None]
                            assert np.all(exceed[:,fixed]==parent[fixed])
                        records.append(dict(seed=seed,stage=stage,world=world,end=end,indicator=indicator,
                                            nominal_min=15*(before-reference).mean(),common_min=15*(common-reference).mean(),
                                            best_menu=15*(minimum-reference).mean(),parent=15*(parent.sum(1)-reference).mean()))
    pd.DataFrame(records).to_csv(root/"e489_late_choice_opportunities"/f"s{seed}"/"timing.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is None:
        pd.concat([pd.read_csv(a.root/"e489_late_choice_opportunities"/f"s{s}"/"timing.csv") for s in range(10,15)]
                  ).to_csv(HERE/"timing.csv",index=False)
    else:
        run(a.root,a.seed)
