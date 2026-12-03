"""Evaluate every reported assignment directly in the underlying physical paths."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from program_policy import HERE, MENU, options, policy


def run(root):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    fb = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    logs = pd.read_csv(HERE/"decisions.csv").groupby(policy.KEY+["width"])
    scores = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["width","method","end"])
    known = pd.read_csv(HERE.parent/"e649/metrics.csv").set_index(policy.KEY+["mode","end"])
    rules = pd.read_csv(HERE/"rules.csv").set_index(["cutoff","width"])
    dates = pd.to_datetime(sorted(set(logs.obj.query("stage=='fit'").day)))
    for (cutoff,width), row in rules.iterrows():
        assert ((dates+pd.Timedelta(days=1)) < pd.Timestamp(cutoff)).sum()==row.days
    for key in calendar.groups:
        days, members, traces, baseline, _, _ = options.cell(root,key,calendar,fb)
        ids = pd.MultiIndex.from_arrays((days,members),names=policy.ID)
        for end in policy.first.ENDS:
            def physical(paths):
                air,nh,do = np.moveaxis(paths[..., :end, :], -1, 0)
                return np.stack([air.sum(axis=-1)/4, 15*(nh>4).sum(axis=-1),
                                 15*(do>2).sum(axis=-1), nh.mean(axis=-1)],axis=-1)
            base = physical(baseline).mean(axis=0)
            costs = physical(traces)
            for arm,mode in ((6,"base"),(9,"fixed")):
                np.testing.assert_allclose(costs[arm].mean(axis=0)-base,
                    known.loc[(*key,mode,end),policy.first.FIELDS].to_numpy(float),atol=1e-8)
            for width in (6,7):
                g = logs.get_group((*key,width)).set_index(policy.ID).loc[ids].reset_index()
                for row in g.itertuples():
                    assert int(rules.loc[(row.cutoff,width),"programs"].split("|")[row.state])==row.arm
                programs = np.array(MENU)[g.arm]
                distinct = np.all(np.any(traces[:6]!=traces[9],axis=(2,3)),axis=0)
                np.testing.assert_array_equal(g.novel, (programs==9)&distinct)
                sums = costs[programs,np.arange(len(days))].sum(axis=0)
                shuffled = np.zeros(4)
                for idx in g.groupby(["day","category"]).indices.values():
                    for source in idx:
                        shuffled += costs[programs[source],idx].mean(axis=0)
                for method,total in (("sensor",sums),("matched",shuffled)):
                    diff = total/len(days)-base
                    rec = scores.loc[(*key,width,method,end)]
                    saving = -100*diff[0]/base[0]
                    np.testing.assert_allclose([*diff,saving],rec[policy.first.FIELDS+["saving"]].to_numpy(float),atol=1e-8)
                    assert bool(rec.half)==bool(saving >= .5-1e-9 and (diff[1:]<=policy.LIMIT[1:]+1e-9).all())
    print(f"Verified {len(scores)} endpoint records, prior recovery arms, table assignments and random counts.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
