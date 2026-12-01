"""Summarize branch opportunities and the archived Lee seed contrasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEE = HERE.parents[2] / "Lee" / "experiments"


def summarize(candidates):
    keys = ["prefix", "seed", "day", "step"]
    assert not candidates.duplicated(keys + ["candidate"]).any()
    assert candidates.groupby(keys).size().eq(5).all()
    for follow in ("actor","selector"):
        counts = candidates[[follow+"_nh",follow+"_do"]]
        assert counts.ge(0).all().all() and counts.le(20).all().all()
        candidates[follow] = counts.sum(axis=1)
    groups = candidates.groupby(keys)
    actor_best = candidates.actor.eq(groups.actor.transform("min"))
    # Duplicated physical commands and arbitrary tie order cannot generate disagreement.
    gaps = candidates[actor_best].groupby(keys).selector.min() - groups.selector.min()
    assert gaps.ge(0).all()
    stats = (3*gaps).rename("minutes").reset_index()
    stats["disjoint"] = stats.minutes.gt(0)
    result = stats.groupby(["prefix","seed"]).agg(
        anchors=("minutes","size"), disjoint=("disjoint","sum"),
        fraction=("disjoint","mean"), mean_gap_min=("minutes","mean"))
    result["passes"] = result.fraction.ge(.05) & result.mean_gap_min.ge(.3)
    return result


def lee_results():
    def read(path):
        return json.loads((LEE/path).read_text())
    matched = read("e63/comparison.json")
    held = {r["policy_seed"]:r["changed_action_fraction"] for r in read("e63/preflight.json")["records"]}
    metrics = ["air_m3","nh4_viol_pct","do_viol_pct","cost"]
    rows = []
    for i,seed in enumerate(matched["policy_seeds"]):
        deltas = [matched["metrics"]["candidate_matched"][m]["paired_difference"][i] for m in metrics]
        rows.append([seed,held[seed],*deltas])
    for record in read("e68/baseline_authentication.json")["records"]:
        assert record["original_fcsrl_air_match"]
        deltas = [record["primary_reference_metrics"][m]-record["original_fcsrl_metrics"][m] for m in metrics]
        rows.append([record["policy_seed"],np.nan,*deltas])
    return pd.DataFrame(rows,columns=["seed","held_change_fraction",*metrics])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidates",type=Path)
    parser.add_argument("out",type=Path)
    a = parser.parse_args()
    result = summarize(pd.read_csv(a.candidates))
    result.to_csv(a.out/"by_seed.csv")
    print(result.to_string())
    lee = lee_results()
    lee.to_csv(a.out/"lee_seed_contrasts.csv",index=False)
    print(lee.to_string(index=False))
    print("Held fraction vs matched candidate minus original FCSRL, exploratory Spearman n=5")
    print(lee.iloc[:5][["held_change_fraction","nh4_viol_pct","do_viol_pct"]].corr("spearman").iloc[0])
