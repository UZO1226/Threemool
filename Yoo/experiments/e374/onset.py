"""Locate paired NH4 exceedance differences on the two observed recovery paths."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e363"))
from report import read_cell, physical


def onset(path, base, start):
    high = path > 4
    original = base > 4
    added = high & ~original
    avoided = original & ~high
    idx = np.flatnonzero(added)
    first = idx[0] if idx.size else None
    phase = "none" if first is None else ("trial" if first < start + 6 else "later")
    return dict(first=first - start + 1 if first is not None else None,
                phase=phase, newly_entered=(not high[first-1]) if first is not None else None,
                added_trial=15*added[start:start+6].sum(), avoided_trial=15*avoided[start:start+6].sum(),
                added_later=15*added[start+6:].sum(), avoided_later=15*avoided[start+6:].sum())


def check_onset():
    base = np.full(16, 4.)
    path = base.copy()
    base[7] = 5
    path[7:9] = 5
    base[12] = 5
    row = onset(path, base, 2)
    assert row['phase'] == 'later' and row['first'] == 7 and not row['newly_entered']
    assert row['added_later'] == row['avoided_later'] == 15 and row['added_trial'] == 0
    path[2] = 5
    assert onset(path, base, 2)['first'] == 1 and onset(path, base, 2)['newly_entered']
    assert onset(base, base, 2)['phase'] == 'none'


def run(root):
    check_onset()
    episodes, directions = [], []
    reference = pd.read_csv(HERE.parent / "e369/metrics.csv").query("arm=='on'").set_index(
        ["seed", "stage", "world", "duration", "end"])
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            signs = {}
            for world in ("raw", "refit"):
                cell = Path(f"s{seed}") / stage / world
                days, members, traces = read_cell(root, cell)
                base = traces["neutral"]
                with np.load(root / "e369_timed_recovery" / cell / "timed.npz") as f:
                    for name, expected in (("day", days), ("member", members)):
                        np.testing.assert_array_equal(f[name], expected)
                    codes, timed, guarded = f["code"], f["trace"], f["audit"][:, :, 0]
                if world == "raw":
                    keys = (days, members, codes)
                else:
                    for a, b in zip(keys, (days, members, codes)):
                        np.testing.assert_array_equal(a, b)
                starts = np.where(codes > 0, 6*((codes-1)//3) + 12, 120)
                ticks = np.arange(120)[None, :]
                before = ticks < starts[:, None]
                trial = ~before & (ticks < starts[:, None] + 6)
                np.testing.assert_array_equal(timed[before], base[before])
                np.testing.assert_array_equal(timed[before | trial], traces["recovery"][before | trial])
                corrections = timed[:,:,0][trial] - guarded[trial]
                assert np.isfinite(corrections).all()
                signs[world] = np.sign(corrections)
                for arm, path in (("latched", traces["recovery"]), ("timed", timed)):
                    for end in (95, 120):
                        delta = physical(path, end)-physical(base, end)
                        expected = reference.loc[(seed, stage, world, arm, end)]
                        np.testing.assert_allclose(delta.mean(0), expected[["air","nh","do","mean_nh4"]].to_numpy(float), atol=1e-8, rtol=0)
                    for i in np.flatnonzero(codes):
                        row = onset(path[i,:,1], base[i,:,1], starts[i])
                        diff = row['added_trial']+row['added_later']-row['avoided_trial']-row['avoided_later']
                        assert diff == delta[i,1]
                        episodes.append(dict(seed=seed, stage=stage, world=world, day=days[i],
                            member=members[i], duration=arm, diff_minutes=diff, delta_air_m3=delta[i,0], **row))
            raw, refit = signs['raw'], signs['refit']
            counts = dict(both_zero=((raw==0)&(refit==0)).sum(), one_zero=((raw==0)^(refit==0)).sum(),
                          opposite=(raw*refit<0).sum(), same=(raw*refit>0).sum())
            assert sum(counts.values()) == len(raw)
            directions.append(dict(seed=seed, stage=stage, **counts))
    events = pd.DataFrame(episodes)
    keys = ["seed", "stage", "world", "day", "member"]
    paired = events.groupby(keys).diff_minutes.transform("min") > 0
    assert events.groupby(keys).size().eq(2).all()
    summaries = []
    for cohort, part in (("active",events), ("net_increase",events[events.diff_minutes>0]), ("both_increase",events[paired])):
        for arm, rows in part.groupby('duration'):
            summaries.append(dict(cohort=cohort, duration=arm, routes=len(rows), trial=(rows.phase=='trial').sum(),
                later=(rows.phase=='later').sum(), none=(rows.phase=='none').sum(),
                entries=rows.newly_entered.eq(True).sum(), median_first_minutes=15*rows['first'].median(),
                **rows[["added_trial","avoided_trial","added_later","avoided_later"]].sum().to_dict()))
    events.to_csv(HERE/"events.csv",index=False)
    pd.DataFrame(summaries).to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(directions).to_csv(HERE/"directions.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
