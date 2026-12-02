"""Aggregate guarded release outcomes against the neutral trajectories."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e363"))
from report import read_cell, physical, MEASURES


def evaluate(root):
    rows, subgroup, authority = [], [], []
    events = pd.read_csv(HERE.parent / "e374/events.csv").query("duration == 'timed' and diff_minutes > 0")
    assert len(events) == 18
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell = Path(f"s{seed}") / stage / world
                day, member, original = read_cell(root,cell)
                neutral = original["neutral"]
                paths = {"latched": original["recovery"], "off": neutral}
                for arm in ("timed","gradual","extended"):
                    project = "e369_timed_recovery" if arm=="timed" else "e375_recovery_release"
                    with np.load(root/project/cell/(arm+".npz")) as f:
                        np.testing.assert_array_equal(f["day"], day)
                        np.testing.assert_array_equal(f["member"],member)
                        paths[arm] = f["trace"]
                        codes = f["code"]
                        start = np.where(codes>0, 6*((codes-1)//3)+12, 120)
                        elapsed = np.arange(120)[None,:] - start[:,None]
                        window = (elapsed>=6) & (elapsed<12)
                        correction = .25*(paths[arm][:,:,0][window]-f["audit"][:,:,0][window])
                        assert np.isfinite(correction).all()
                        authority.append(dict(seed=seed,stage=stage,world=world,arm=arm,
                            active=(codes>0).sum(),samples=len(correction),changed=np.count_nonzero(correction),
                            added_m3=correction[correction>0].sum(),removed_m3=-correction[correction<0].sum()))
                key = dict(seed=seed,stage=stage,world=world)
                at_risk = events[(events.seed==seed)&(events.stage==stage)&(events.world==world)]
                for arm, trace in paths.items():
                    for end in (95,120):
                        base = physical(neutral,end)
                        delta = physical(trace,end) - base
                        mean = delta.mean(axis=0)
                        pct = -100 * mean[0]/base[:,0].mean()
                        safe = (mean[1:] <= [0,0,.05]).all()
                        rows.append(dict(**key,arm=arm,end=end,**dict(zip(MEASURES,mean)),
                                         saving_pct=pct,safe=safe,half=safe and pct>=.5))
                    for r in at_risk.itertuples():
                        i, = np.flatnonzero((day==r.day)&(member==r.member))
                        if arm=="timed":
                            assert delta[i,1]==r.diff_minutes
                        subgroup.append(dict(**key,day=r.day,member=r.member,arm=arm,**dict(zip(MEASURES,delta[i]))))
    table = pd.DataFrame(rows)
    old = pd.read_csv(HERE.parent / "e369/metrics.csv").query("arm == 'on'").rename(columns={"arm":"selection","duration":"arm"})
    cols = ["seed","stage","world","arm","end"]
    both = old.merge(table,on=cols,validate="one_to_one")
    assert len(both)==80
    for k in (*MEASURES,"saving_pct","half"):
        np.testing.assert_allclose(both[k+"_x"],both[k+"_y"],atol=1e-8,rtol=0)
    table.to_csv(HERE/"metrics.csv",index=False)
    table.groupby(["seed","stage","arm"]).half.all().to_csv(HERE/"by_seed.csv")
    pd.DataFrame(authority).to_csv(HERE/"corrections.csv",index=False)
    pd.DataFrame(subgroup).to_csv(HERE/"subgroup.csv",index=False)
    print(table.groupby(["arm","end"]).half.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    evaluate(parser.parse_args().root)
