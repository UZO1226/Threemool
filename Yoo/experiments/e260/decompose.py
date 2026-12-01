"""Recover controller, plant, calendar and interaction contrasts from paired full days."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

METRICS=["air","nh","do"]


def outcomes(f,mask):
    return np.column_stack([.25*f["air"][mask].sum(axis=1),
                            15*(f["nh4"][mask]>4).sum(axis=1),15*(f["max_do"][mask]>2).sum(axis=1)])


def report(root,out):
    directory=root/"e260_cross"
    records=[]
    parts=[]
    for seed,world in product(range(10,15),("raw","refit")):
        observed={}
        for period,c,p in (("early",108,108),*(("late",c,p) for c,p in product((108,148),repeat=2))):
            use_archive=period=="early" or (c==p==148)
            def path(scale):
                if use_archive:
                    return root/"e201"/world/f"p{p}_s{seed}"/f"shield_actor_{scale}.npz"
                return directory/f"c{c}_p{p}"/world/f"s{seed}_{scale}.npz"
            with np.load(path(1000)) as base,np.load(path(900)) as reduced:
                for key in ("day","member"):
                    np.testing.assert_array_equal(base[key],reduced[key])
                assert base["air"].shape==reduced["air"].shape==(200,95)
                days=np.unique(base["day"])
                assert len(days)==40
                mask=np.isin(base["day"],days[20:])
                assert mask.sum()==100
                before=outcomes(base,mask)
                after=outcomes(reduced,mask)
                delta=(after-before).mean(axis=0)
                saving=-100*delta[0]/before[:,0].mean()
                records.append(dict(period=period,controller=c,plant=p,seed=seed,model=world,
                                    **dict(zip(METRICS,delta)),saving_pct=saving,
                                    passed=saving>=.5 and max(delta[1:])<=0))
                observed[period,c,p]=delta
        first=observed["early",108,108]
        old=observed["late",108,108]
        controller=observed["late",148,108]-old
        plant=observed["late",108,148]-old
        last=observed["late",148,148]
        components={"calendar":old-first,"controller":controller,"plant":plant,
                    "interaction":last-old-controller-plant}
        np.testing.assert_allclose(sum(components.values()),last-first,atol=1e-8)
        for kind,change in dict(components,total=last-first).items():
            parts.append(dict(seed=seed,model=world,source=kind,**dict(zip(METRICS,change))))
    out.mkdir(parents=True,exist_ok=True)
    scores=pd.DataFrame(records)
    scores.to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(parts).to_csv(out/"components.csv",index=False)
    v=scores.query("controller==108 and plant==108").groupby("seed").passed.all()
    v.to_csv(out/"verdict.csv")
    print(v.to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    report(a.root,a.out)
