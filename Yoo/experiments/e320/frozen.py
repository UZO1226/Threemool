"""Keep controller identities fixed from calibration through deployment."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "e318"))
from run_first import decode
from router import (Controller, NEUTRAL, eligible_days, encode, inputs, library_codes, replay,
                    select_gate, starting_features, train_groups)
from run_load import main, save_complete

PROJECT = "e320_frozen_candidates"
METHODS = ("fixed_even", "refit_even", "fixed_odd", "refit_odd")


def split_weeks(eligible, parity):
    weeks = np.arange(len(eligible)) // 7
    base = eligible & (weeks % 2 == parity)
    calibration = eligible & ~base
    assert not np.intersect1d(weeks[base], weeks[calibration]).size
    np.testing.assert_array_equal(base | calibration, eligible)
    return base, calibration


def fit(history, windows, dates, stage):
    masks, group = np.unique(eligible_days(dates, history["day"], stage), axis=0, return_inverse=True)
    results = {method: [None] * len(dates) for method in METHODS}

    def library(mask):
        rules = train_groups(windows[mask], history["cost"][:, mask],
                             history["volume"][:, mask], include_load=False)
        return NEUTRAL, rules["pooled"].low, rules["quality"].low, rules["quality"].high

    for index, eligible in enumerate(masks):
        refitted = library(eligible)
        for parity, tag in enumerate(("even", "odd")):
            base, calibration = split_weeks(eligible, parity)
            pool = library(base)
            x = windows[calibration]
            rule, _ = select_gate(pool, library_codes(pool, x), starting_features(x[:, 0]),
                                  history["cost"][:, calibration], history["volume"][:, calibration])
            for target in np.flatnonzero(group == index):
                results["fixed_" + tag][target] = rule
                results["refit_" + tag][target] = replace(rule, policies=refitted)
    return results


def validate(root, stage, seed):
    folder = root / PROJECT / f"s{seed}"
    rows = []
    with np.load(folder / f"rules_{stage}.npz") as locked:
        if stage in ("fit", "check"):
            parent = root / "e317_portfolio" / f"s{seed}"
            with np.load(parent / f"rules_{stage}.npz") as reference:
                np.testing.assert_array_equal(locked["refit_even"][:,:60], reference["held_week"][:,:60])
        for tag in ("even", "odd"):
            fixed, refit = ("fixed_" + tag, "refit_" + tag)
            np.testing.assert_array_equal(locked[fixed][:,60:], locked[refit][:,60:])
            np.testing.assert_array_equal(locked["refit_even"][:,:60], locked[refit][:,:60])
            for world in ("raw", "refit"):
                evaluated = {}
                for method in (fixed, refit):
                    with np.load(folder/stage/world/(method+".npz")) as trace:
                        states = trace["readings"]
                        days = trace["day"][::5]
                        codes, choices = [], []
                        for row, x in zip(locked[method], states, strict=True):
                            rule = decode(row)
                            codes.append(library_codes(rule.policies, x[None])[0])
                            left = rule.column < 0 or starting_features(x[0])[rule.column] <= rule.cut
                            choices.append(rule.left if left else rule.right)
                        codes = np.array(codes)
                        actual = codes[np.arange(len(codes)), choices]
                        np.testing.assert_array_equal(trace["code"], np.repeat(actual, 5))
                        evaluated[method] = np.array(choices), codes, actual
                c1, ids1, a1 = evaluated[fixed]
                c2, ids2, a2 = evaluated[refit]
                np.testing.assert_array_equal(c1, c2)
                for i, day in enumerate(days):
                    rows.append(dict(seed=seed, stage=stage, world=world, parity=tag, day=day,
                                     choice=c1[i], fixed=a1[i], refit=a2[i],
                                     pooled_changed=ids1[i,1]!=ids2[i,1],
                                     low_changed=ids1[i,2]!=ids2[i,2], high_changed=ids1[i,3]!=ids2[i,3]))
    frame = pd.DataFrame(rows)
    a, b = (frame[frame.world==w].drop(columns="world").reset_index(drop=True) for w in ("raw","refit"))
    pd.testing.assert_frame_equal(a,b)
    save_complete(a, folder / f"schedules_{stage}.csv")


if __name__ == "__main__":
    main(project=PROJECT, signals=dict.fromkeys(METHODS, "opening"), planner=fit, validate=validate,
         controller=Controller, encode=encode, replay=replay, read_inputs=inputs)
