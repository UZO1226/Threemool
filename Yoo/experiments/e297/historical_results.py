"""Reconstruct each period result and count seeds passing both historical periods."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from run_pair import CONTROL, NEW, PROJECT, VALUE, WORLDS, save_complete
from profile_results import stage_results


def changed_dates(root, seed, stage):
    data = pd.read_csv(root/PROJECT/f"s{seed}"/f"operated_{stage}.csv")
    rows = []
    for rep in ("fcsrl","sensor"):
        pair = data[data.method.isin([f"best_{rep}",f"neutral_{rep}"])]
        assert not pair.duplicated(["world","method","day"]).any()
        assert (pair.groupby(["day","method"]).code.nunique()==1).all()
        codes = pair[pair.world=="raw"].pivot(index="day",columns="method",values="code")
        new, old = (codes[f"{k}_{rep}"] for k in ("best","neutral"))
        changed = new != old
        assert len(new)==12
        row = dict(seed=seed,stage=stage,representation=rep,changed_dates=int(changed.sum()),
                   both_active_changed=int((changed & (new!=0) & (old!=0)).sum()),
                   best_only=int(((new!=0) & (old==0)).sum()),neutral_only=int(((new==0) & (old!=0)).sum()))
        assert row["changed_dates"] == row["both_active_changed"] + row["best_only"] + row["neutral_only"]
        for world in WORLDS:
            frame = pair[pair.world==world]
            effects = ["saved_m3","nh","do","mean_nh4"]
            a,b = (frame[frame.method==f"{k}_{rep}"].set_index("day").loc[codes.index,effects] for k in ("best","neutral"))
            gap = a-b
            np.testing.assert_allclose(gap.loc[~changed],0.,atol=1e-9,rtol=0)
            row[world+"_extra_saved_m3_per_day"] = gap.saved_m3.mean()
        rows.append(row)
    return rows


def collect(root, seeds):
    sources = {**dict.fromkeys(NEW, PROJECT), **CONTROL}
    tables, choices = [], []
    for seed in seeds:
        for stage in ("fit","check"):
            saved = pd.read_csv(root/PROJECT/f"s{seed}"/f"physical_{stage}.csv")
            assert len(saved)==2*len(sources) and not saved.duplicated(["method","world"]).any()
            original = pd.read_csv(root/VALUE/f"s{seed}"/f"physical_{stage}.csv")
            for world in WORLDS:
                rows, _ = stage_results(root,seed,stage,world,sources)
                for row in rows:
                    method = row["method"]
                    ref = saved[(saved.method == method) & (saved.world == world)].iloc[0]
                    assert (ref.seed,ref.stage,ref.dates) == (seed,stage,12)
                    np.testing.assert_allclose([ref.saving_pct,ref.saved_m3,ref.nh,ref.do,ref.mean_nh4],
                        [row["saving_pct"],-row["air"],row["nh"],row["do"],row["mean_nh4"]],atol=1e-9,rtol=0)
                    assert row["strong"] == ref.strong
                    if method in CONTROL:
                        other = original[(original.world==world)&(original.method==method)].iloc[0]
                        np.testing.assert_allclose(ref[["saving_pct","nh","do","mean_nh4"]].to_numpy(float),
                            other[["saving_pct","nh","do","mean_nh4"]].to_numpy(float),atol=1e-9,rtol=0)
                        assert other.strong == ref.strong
            tables.append(saved)
            choices.extend(changed_dates(root,seed,stage))
    measured = pd.concat(tables,ignore_index=True)
    verdict = measured.groupby(["seed","method","stage"]).strong.all().unstack("stage")
    verdict["both_periods"] = verdict.fit & verdict.check
    return measured, verdict.reset_index(), pd.DataFrame(choices)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",type=int,choices=range(10,15),nargs="+",default=list(range(10,15)))
    a=p.parse_args()
    assert len(set(a.seeds)) == len(a.seeds)
    measurements, verdict, choices = collect(a.root,a.seeds)
    if sorted(a.seeds) == list(range(10,15)):
        folder=a.root/PROJECT
        with (folder/".summary.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            save_complete(measurements,folder/"historical_physical.csv")
            save_complete(verdict,folder/"historical_verdict.csv")
            save_complete(choices,folder/"reference_changes.csv")
    print(verdict.groupby("method")[["fit","check","both_periods"]].sum().to_string(),flush=True)
