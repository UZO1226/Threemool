"""Score the oxygen ceiling against direct ammonia PI and both DO setpoints."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("setpoint_report",HERE.parent/"e361/report.py")
setpoints=importlib.util.module_from_spec(spec)
spec.loader.exec_module(setpoints)

def count_caps(root):
    rows=[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/"e358_bounded_ammonia_pi"/cell/"both.npz") as f:
                    direct=f["trace"][:,:,0]
                for arm in ("continuous","approaching"):
                    with np.load(root/"e362_oxygen_override"/cell/(arm+".npz")) as f:
                        trace=f["trace"]
                        base,target,_=f["audit"].transpose(2,0,1)
                    nh=np.roll(trace[:,:,1].astype(np.float32).astype(float),1,axis=1)
                    prev=np.roll(nh,1,axis=1)
                    air=np.roll(trace[:,:,0],1,axis=1)
                    uncapped=np.clip(air+4000*(nh-prev)+1600*(nh-3.2),0,9000)
                    active=np.isfinite(base)
                    bounded=active & (np.clip(target-base,-450,450)!=np.clip(uncapped-base,-450,450))
                    assert np.all(target[active]<=uncapped[active])
                    rows.append(dict(seed=seed,stage=stage,world=world,arm=arm,
                                     lowered=int((target<uncapped).sum()),bounded=int(bounded.sum()),
                                     paths=int((trace[:,:,0]!=direct).any(axis=1).sum())))
    pd.DataFrame(rows).to_csv(HERE/"caps.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root=parser.parse_args().root
    setpoints.run(root,output=HERE,override=True)
    count_caps(root)
