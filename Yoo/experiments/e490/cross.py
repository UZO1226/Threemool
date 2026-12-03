"""Compare the same late recovery action with two earlier forecast policies."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("late_control",HERE.parent/"e488"/"recovery.py")
late=importlib.util.module_from_spec(spec)
spec.loader.exec_module(late)
PROJECT="e490_late_after_short_horizon"
METHODS=("original","high_four")


def report(root):
    all_metrics,activities,changed=[],[],[]
    for seed in range(10,15):
        folder=f"s{seed}"
        for horizon,project in ((1,PROJECT),(3,late.PROJECT)):
            src=root/project/folder
            for filename,rows in (("metrics",all_metrics),("activity",activities)):
                d=pd.read_csv(src/f"{filename}.csv")
                rows.append(d[d.method.isin(METHODS)].assign(horizon=horizon))
        for stage in ("fit","check"):
            for world in late.pi.WORLDS:
                saved={}
                for method in METHODS:
                    name=f"{stage}_{world}_{method}.npz"
                    with np.load(root/PROJECT/folder/name) as short,np.load(root/late.PROJECT/folder/name) as long:
                        for key in ("day","member","code"):
                            np.testing.assert_array_equal(short[key],long[key])
                        same=short["mask"]==long["mask"]
                        if saved:
                            np.testing.assert_array_equal(same,saved["same"])
                        saved["same"]=same
                        s,l=short["trace"],long["trace"]
                        np.testing.assert_array_equal(s[same],l[same])
                        np.testing.assert_array_equal(short["selected"][same],long["selected"][same])
                        saved[method]=(s,l)
                        changed.append(dict(seed=seed,stage=stage,world=world,method=method,
                                            different_masks=int((~same).sum()),different_paths=int((s!=l).any(axis=(1,2)).sum())))
                short_on,long_on=saved["high_four"]
                short_off,long_off=saved["original"]
                for end,label in ((95,"day"),(120,"carry")):
                    interaction=(late.measures(short_on,end)-late.measures(short_off,end)
                                 -late.measures(long_on,end)+late.measures(long_off,end))
                    # Directly sum pointwise contrasts on the paths where the policies differ.
                    def points(x):
                        a,n,o=np.moveaxis(x[:,:end],-1,0)
                        return np.stack((a*.25,15.*(n>4),15.*(o>2),n/end),axis=-1)
                    z=(points(short_on)-points(short_off))-(points(long_on)-points(long_off))
                    assert (z[same]==0).all()
                    np.testing.assert_allclose(interaction,z.sum(1).mean(0),rtol=0,atol=1e-8)
                    changed[-1][label+"_interaction_m3"]=interaction[0]
                    changed[-1][label+"_interaction_nh_min"]=interaction[1]
    metrics=pd.concat(all_metrics,ignore_index=True)
    metrics.to_csv(HERE/"metrics.csv",index=False)
    metrics.groupby(["seed","horizon","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    pd.concat(activities,ignore_index=True).to_csv(HERE/"activity.csv",index=False)
    pd.DataFrame(changed).to_csv(HERE/"comparisons.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        late.run(a.root,a.seed,a.pilot,parent_method="one_hour",project=PROJECT,methods=METHODS)
