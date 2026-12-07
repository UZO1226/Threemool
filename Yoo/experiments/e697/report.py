"""Summarize event-matched probes and checked first-alarm branches."""
from argparse import ArgumentParser
from pathlib import Path
import itertools

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CELL = ["seed","stage","world"]
EVENT = CELL + ["row","alarm"]


def report(root):
    src = root / "e697_alarm_lead"
    summary = pd.read_csv(HERE.parent / "e696/usage.csv").query("mode=='free'").set_index(CELL)
    probes, effects = [], []
    for seed,stage,world in itertools.product(range(10,15),("fit","check"),("raw","refit")):
        prefix = src / f"s{seed}" / f"{stage}_{world}"
        survey = pd.read_csv(str(prefix)+"_probes.csv")
        effect = pd.read_csv(str(prefix)+"_effects.csv")
        assert len(survey) == 20*summary.loc[seed,stage,world].risk
        assert not survey.duplicated(EVENT+["step","lead"]).any()
        if len(survey):
            pd.testing.assert_frame_equal(survey.loc[survey["first"],EVENT+["step","lead","available"]].sort_values(EVENT+["step","lead"]).reset_index(drop=True),
                effect[EVENT+["step","lead","available"]].sort_values(EVENT+["step","lead"]).reset_index(drop=True))
            assert effect[EVENT].drop_duplicates().groupby("row").size().eq(1).all()
            probes.append(survey)
            effects.append(effect)
    p = pd.concat(probes,ignore_index=True)
    e = pd.concat(effects,ignore_index=True)
    p["size"] = p.step.abs()
    e["size"] = e.step.abs()
    before = np.maximum(e[["alarm_nh_before","alarm_do_before"]].to_numpy() - [4.,2.],0)
    after = np.maximum(e[["alarm_nh_after","alarm_do_after"]].to_numpy() - [4.,2.],0)
    e["water_better"] = (after<=before).all(axis=1)&(after<before).any(axis=1)
    e["water_worse"] = (after>before).any(axis=1)
    e["safer30"] = (e.delta_nh_minutes<=0)&(e.delta_do_minutes<=0)&((e.delta_nh_minutes<0)|(e.delta_do_minutes<0))
    e["joint30"] = (e.delta_air_m3<0)&(e.delta_nh_minutes<=0)&(e.delta_do_minutes<=0)
    np.testing.assert_array_equal(before[~e.available],after[~e.available])
    assert (e.loc[~e.available,["delta_air_m3","delta_nh_minutes","delta_do_minutes"]]==0).all().all()
    def summarize(frame, fields):
        events = frame.groupby(EVENT+["lead","size"])[fields].max().reset_index()
        events["events"] = 1
        return events.groupby(["lead","size"])[["events",*fields]].sum().reset_index()
    all_counts = summarize(p,["eligible","available"])
    first_counts = summarize(e,["eligible","available","water_better","water_worse","safer30","joint30"])
    detail = e[e.available].sort_values(EVENT+["lead","step"])
    by_path = e.groupby(EVENT+["day","member"]).agg(
        feasible=("available","any"), alarm_better=("water_better","any"),
        safer30=("safer30","any"), joint30=("joint30","any")).reset_index()
    all_five = p.groupby(EVENT).eligible.transform("all")
    paired = summarize(p[all_five],["eligible","available"]) if all_five.any() else all_counts.iloc[:0]
    assert len(by_path) == first_counts.events.iloc[0]
    now = p[p.lead.eq(0)].copy()
    now["no_request_change"] = now.wanted==now.request
    now["same_supply"] = now.candidate==now.base
    now["base_at_max"] = now.base>=9000-1e-6
    reasons = now.groupby(["step"])[["no_request_change","same_supply","available","base_at_max"]].sum().reset_index()
    for name,frame in (("all_alarms",all_counts),("first_alarms",first_counts),("changed_branches",detail),("alarm_requests",reasons),
                       ("complete_windows",paired),("paths",by_path)):
        frame.to_csv(HERE/f"{name}.csv",index=False)
    print(all_counts.to_string(index=False))
    print(first_counts.to_string(index=False))
    print(reasons.to_string(index=False))

if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    report(p.parse_args().root)
