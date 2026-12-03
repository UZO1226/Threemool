"""Construct the executable two-stage menu and test admission before fitting sensors."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e627 import continuation

first = continuation.first


def construct(key, choices, traces, root):
    seed, stage, world = key
    with np.load(root / first.prefix.PROJECT / f"s{seed}" / f"{stage}_{world}.npz") as f:
        labels, code = f["labels"], f["code"]
    start = np.where(code, 15+6*((code-1)//3), 0)
    rows = np.arange(len(code))
    first_supply = traces[:, rows, start, 0].T
    second_supply = traces[:, rows, start+1, 0].T
    arms = []
    for col in ("low_id", "high_id"):
        equal = labels == choices[col].to_numpy()[:, None]
        assert equal.any(axis=1).all()
        keep = equal.argmax(axis=1)
        same = first_supply == first_supply[rows, keep, None]
        opposite = second_supply != second_supply[rows, keep, None]
        eligible = same & opposite & (code[:, None] > 0)
        switch = np.where(eligible.any(axis=1), eligible.argmax(axis=1), keep)
        mask = np.arange(traces.shape[2])[None, :] <= start[:, None]
        np.testing.assert_array_equal((traces[keep, rows]-traces[switch, rows])*mask[..., None], 0)
        arms.extend((keep, switch))
    arms = np.stack(arms, axis=1)
    # Both first deliveries and every attainable second delivery under each first are represented.
    available = np.column_stack((first_supply[rows[:, None], arms], second_supply[rows[:, None], arms]))
    for a in range(5):
        assert ((first_supply[:, a, None] == available[:, :4]) &
                (second_supply[:, a, None] == available[:, 4:])).any(axis=1).all()
    return arms, start, code


def run(root, pilot):
    directory = HERE.parent/"e626"
    decisions = pd.read_csv(directory/"decisions.csv")
    metrics = pd.read_csv(directory/"metrics.csv").set_index(first.KEY+["method", "end"])
    old = pd.read_csv(continuation.HERE/"bounds.csv").query("not correction").set_index(first.KEY+["menu"])
    bounds, schedules, outputs, offers = [], [], [], []
    for key, group in decisions.groupby(first.KEY):
        if pilot and key[0] != 11:
            continue
        choices, both, neutral, _, _, cost, separate = continuation.prepare(root, key, group, metrics)
        traces = both[:5]
        arms, start, code = construct(key, choices, traces, root)
        rows = np.arange(len(code))
        same_trace = np.zeros((len(code), 5), bool)
        for arm in arms.T:
            same_trace |= (traces == traces[arm, rows][None]).all(axis=(-1,-2)).T
        for i, (day, member) in enumerate(choices.index):
            offers.append(dict(zip(first.KEY, key)) | dict(day=day, member=member, start=start[i], active=code[i]>0) |
                          dict(zip(("low_keep","low_change","high_keep","high_change"), arms[i])))
        pick, n = first.count_edits(cost, separate, ~same_trace, arms[:, 0], False)
        ids = dict(zip(first.KEY, key))
        broad = old.loc[(*key, "free_60_75"), "possible"]
        restricted = old.loc[(*key, "fixed_tail"), "possible"]
        assert (pick is not None) == broad and (not restricted or n==0)
        bounds.append(ids | dict(minimum=n, possible=n==0, full=broad))
        if pick is None:
            continue
        for (day, member), a, outside in zip(choices.index, pick, ~same_trace[rows,pick]):
            schedules.append(ids | dict(day=day, member=member, rank=a, outside=outside))
        for end in first.ENDS:
            base = first.costs(neutral, end).mean(axis=0)
            delta = first.costs(traces[pick, rows], end).mean(axis=0)-base
            saving = -100*delta[0]/base[0]
            assert saving >= .5-1e-8 and (delta[1:] <= np.array([0,0,.05])+1e-8).all()
            outputs.append(ids | dict(end=end,saving=saving) | dict(zip(first.FIELDS, delta)))
    result = pd.DataFrame(bounds)
    seeds = result.groupby(["seed","stage"]).possible.all().unstack()
    print(seeds)
    if not pilot:
        for name, data in (("bounds",result),("offers",offers),("witness",schedules),("endpoints",outputs)):
            pd.DataFrame(data).to_csv(HERE/f"{name}.csv", index=False)
    return seeds.all(axis=1).sum()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
