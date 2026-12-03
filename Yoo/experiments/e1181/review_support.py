"""Check recorded volumes in the published e139 audit and split metadata only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=Path("/home/jio/fcsrl_src/results")
splits=json.loads((here.parent/"e30/data_manifest.json").read_text())["splits"]
old={d for i,d in enumerate(splits["train"]) if i//7 in (3,7,11,15,19,23)}
with np.load(root/"e1176/actions.npz") as z:
    current=set(z["day"])
print("135 dates overlap e68",len(current & old))
prior=pd.read_csv(here.parent/"e139/replay.csv",usecols=["prefix","day","air_m3","clipped_steps"])
levels=pd.read_csv(here/"levels.csv")
seeds=pd.read_csv(here/"by_seed.csv")
for prefix in (108,148):
    v=prior[prior.prefix==prefix]
    days=set(v.day)
    assert days==set(splits["train"][prefix:prefix+40]) and len(days)==40
    assert not days & (set(splits["val"])|set(splits["test"])) and not v.clipped_steps.any()
    print(prefix,"old 42 overlap",sorted(days & old),"current 135 overlap",len(days & current))
    sub=levels[levels.prefix==prefix]
    mean=v.air_m3.mean()
    print("volume, range as percent of recorded mean",mean,100*sub.low.min()/mean,100*sub.high.max()/mean)
    print(sub.groupby("arm").nh4_min.mean())
    s=seeds[seeds.prefix==prefix]
    print(s[s.effect=="interaction"][["seed","nh4_min","do_min"]].round(1).to_string(index=False))
    print("DO simple effects min max",s[s.effect.isin(["C-A","R-B"])].do_min.agg(["min","max"]).values)
