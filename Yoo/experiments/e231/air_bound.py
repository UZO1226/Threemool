"""Upper bound for a narrow recorded-air search with the most favorable floor."""
from pathlib import Path
import numpy as np

root=Path("/home/jio/fcsrl_src/results")
for w in ("raw","refit"):
    bounds=[]
    for m in range(5):
        with np.load(root/f"e223/{w}/m{m}_g16.npz") as z:
            air=z["record"][:,:,0]
            assert (air>=0).all() and air.max()<=9000
            # Every eligible state-dependent floor is at least this low.
            lower=np.clip(np.maximum(.999*air,z["floor"].min()),0,9000)
            upper=100*(1-lower.sum(1)/air.sum(1))
            assert (upper<=.100000001).all()
            bounds.append(upper)
    print(w,"optimistic 34-day mean saving upper bound (%)",np.mean(bounds),
          "highest single-day bound (%)",np.max(bounds))
