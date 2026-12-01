"""Locate historical-reference differences using the same donor days, neutral path and fixed schedule."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_scenarios import DailySchedule, HistoricalStudy, PROJECT, evaluate, park
from scenario_inputs import opening_observation, scenario_record


def run_pair(study, world, records, days, code):
    env = type(study.envs[world])(records, study.plants[world])
    episodes = park.choices.old.all_episodes(days, 5)
    base = evaluate(study, env, episodes, "neutral", None)
    selector = DailySchedule("committed_scenario", None, np.full(len(episodes), code))
    intervention = evaluate(study, env, episodes, "committed_scenario", None, select_profile=selector)
    def values(t):
        return np.column_stack([.25*t["air"].sum(axis=1), 15*(t["nh4"]>4.).sum(axis=1),
                                15*(t["max_do"]>2.).sum(axis=1), t["nh4"].mean(axis=1)])
    delta = values(intervention)-values(base)
    delta[:,0] *= -1
    return delta, base, intervention


def verify(root, seed, stage, target, world, code):
    study = HistoricalStudy(seed, root/PROJECT)
    path = study.out/"forecasts"/stage/f"{target}_donor_start_{world}.npz"
    with np.load(path) as source:
        days = source["neighbors"].tolist()
        expected = source["delta"][:,:,code].reshape(-1,4)
    reconstructed = {d: scenario_record(opening_observation(study.days[d]), study.days[d]["exo"],
                                        study.days[d]["frac"]) for d in days}
    preserved = {}
    for d, rec in reconstructed.items():
        preserved[d] = {k:v.copy() for k,v in rec.items()}
        for k in ("state","zone","air","exo"):
            preserved[d][k][0] = study.days[d][k][0]
    a, _, _ = run_pair(study, world, reconstructed, days, code)
    np.testing.assert_allclose(a, expected, rtol=0., atol=1e-9)
    b, base, changed = run_pair(study, world, preserved, days, code)
    c, full_base, full_changed = run_pair(study, world, study.days, days, code)
    for left, right in ((base,full_base),(changed,full_changed)):
        for key in ("air","nh4","max_do","profile"):
            np.testing.assert_array_equal(left[key],right[key])
    np.testing.assert_array_equal(b,c)
    parent = root/"e292_calendar_coverage"/f"s{seed}"/"training"/world
    batches = {}
    reference = []
    for day in days:
        with np.load(parent/f"{day}.npz") as f:
            batch = tuple(f["weekly_batch"].tolist() if "weekly_batch" in f else study.dates["fit"])
            archived = f["outcomes"][:,code]
        if batch not in batches:
            batches[batch] = run_pair(study, world, study.days, batch, code)[0].reshape(len(batch),5,4)
        replay = batches[batch][batch.index(day)]
        np.testing.assert_allclose(archived, replay, rtol=0., atol=1e-9)
        reference.append(archived)
    columns = ["air_saved_m3","nh_minutes","do_minutes","mean_nh4"]
    table = pd.DataFrame([a.mean(axis=0),b.mean(axis=0),np.concatenate(reference).mean(axis=0)],
                         index=["sensor_reconstruction","exact_opening_four_donors","exact_opening_original_batch"],
                         columns=columns)
    table.index.name="replay"
    return table


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    p.add_argument("--stage",required=True,choices=("fit","check","early","late"))
    p.add_argument("--target",required=True)
    p.add_argument("--world",required=True,choices=("raw","refit"))
    p.add_argument("--code",type=int,required=True,choices=range(1,22))
    a=p.parse_args()
    print(verify(a.root,a.seed,a.stage,a.target,a.world,a.code).to_csv(),end="")
