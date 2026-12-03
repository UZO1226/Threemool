"""Bound first-flow selection with successively fewer restrictions on its continuation."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e625 import first


def prepare(root, key, decisions, metrics):
    seed, stage, world = key
    with np.load(root / first.prefix.PROJECT / f"s{seed}" / f"{stage}_{world}.npz") as f:
        index = pd.MultiIndex.from_arrays([f["day"], f["member"]], names=first.ID)
        code, labels, neutral = f["code"], f["labels"], f["neutral"]
        traces = np.concatenate((f["original"], f["adjusted"]))
    choices = decisions.set_index(first.ID).loc[index]
    assert index.is_unique and len(choices) == len(decisions) == len(index)
    rr = np.arange(len(index))
    start = np.where(code, 15 + 6*((code-1)//3), 0)
    flows = np.stack([traces[:, rr, start+j, 0].T for j in range(3)], axis=-1)
    np.testing.assert_array_equal(flows[:, :5], flows[:, 5:])
    contributions = []
    for end in first.ENDS:
        base = first.costs(neutral, end)
        delta = np.stack([first.costs(tr, end)-base for tr in traces], axis=1)
        delta[..., 0] *= 100/base[:, 0].mean()
        contributions.append(delta/len(rr))
    cost = first.prefix.step.capacity.contributions(traces, neutral)
    separate = np.concatenate(contributions, axis=-1)
    np.testing.assert_allclose(cost.reshape(separate.shape), separate, atol=1e-8, rtol=0)
    matches = []
    ranks = []
    for name, col in (("low", "lower"), ("high", "upper")):
        same_label = labels == choices[name+"_id"].to_numpy()[:, None]
        assert same_label.any(axis=1).all()
        rank = same_label.argmax(axis=1)
        ranks.append(rank)
        flow = flows[rr, rank]
        np.testing.assert_allclose(flow[code>0, 0], choices.loc[code>0, col], atol=1e-9, rtol=0)
        same = flows == flow[:, None, :]
        matches.append(np.logical_and.accumulate(same, axis=2))
        # Equal executed commands produce the same complete trajectory at the same correction setting.
        for action in range(traces.shape[0]):
            rows = np.flatnonzero(same[:, action].all(axis=1))
            equivalent = rank[rows] + (5 if action >= 5 else 0)
            np.testing.assert_array_equal(traces[action, rows], traces[equivalent, rows])
        for end in first.ENDS:
            base = first.costs(neutral, end).mean(axis=0)
            delta = first.costs(traces[rank, rr], end).mean(axis=0)-base
            expected = metrics.loc[(*key, name, end), [*first.FIELDS, "saving"]]
            np.testing.assert_allclose(np.r_[delta, -100*delta[0]/base[0]], expected.to_numpy(float), atol=1e-8, rtol=0)
    paired = matches[0] | matches[1]
    assert paired[:, :, 0].all()
    return choices, traces, neutral, paired, ranks[0], cost, separate


def run(root, pilot):
    previous = pd.read_csv(first.prefix.HERE/"bounds.csv").query("locked==0").set_index(first.KEY+["correction"])
    directory = HERE.parent/"e626"
    decisions = pd.read_csv(directory/"decisions.csv")
    metrics = pd.read_csv(directory/"metrics.csv").set_index(first.KEY+["method", "end"])
    bounds, witnesses, endpoints = [], [], []
    for key, group in decisions.groupby(first.KEY):
        if pilot and key[0] != 11:
            continue
        choices, traces, neutral, paired, rank, cost, separate = prepare(root, key, group, metrics)
        rr = np.arange(len(rank))
        for length, menu in ((3, "fixed_tail"), (2, "free_75"), (1, "free_60_75")):
            outside = ~paired[:, :, length-1]
            for correction in (False, True):
                selection, minimum = first.count_edits(cost, separate, outside, rank, correction)
                feasible = selection is not None
                assert feasible == previous.loc[(*key, correction), "feasible"]
                record = dict(zip(first.KEY, key)) | dict(menu=menu, correction=correction)
                bounds.append(record | dict(unrestricted=feasible, minimum=minimum, possible=minimum==0))
                if not feasible:
                    continue
                assert outside[rr, selection].sum() == minimum
                for end in first.ENDS:
                    base = first.costs(neutral, end).mean(axis=0)
                    delta = first.costs(traces[selection, rr], end).mean(axis=0)-base
                    saving = -100*delta[0]/base[0]
                    assert saving >= .5-1e-8 and (delta[1:] <= np.array([0, 0, .05])+1e-8).all()
                    endpoints.append(record | dict(end=end, saving=saving) | dict(zip(first.FIELDS, delta)))
                for (day, member), pick, changed in zip(choices.index, selection, outside[rr, selection]):
                    witnesses.append(record | dict(day=day, member=member, rank=pick%5, late=pick>=5, outside=changed))
    result = pd.DataFrame(bounds)
    order = result.pivot(index=first.KEY+["correction"], columns="menu", values="minimum").fillna(np.inf)
    assert (order.free_60_75 <= order.free_75).all() and (order.free_75 <= order.fixed_tail).all()
    correction = result.pivot(index=first.KEY+["menu"], columns="correction", values="minimum").fillna(np.inf)
    assert (correction[True] <= correction[False]).all()
    seeds = result.groupby(["seed", "stage", "menu", "correction"]).possible.all().reset_index()
    print(seeds.groupby(["seed", "menu", "correction"]).possible.all().groupby(["menu", "correction"]).sum().unstack())
    if not pilot:
        for name, rows in (("bounds", result), ("by_seed", seeds), ("metrics", endpoints), ("witness", witnesses)):
            pd.DataFrame(rows).to_csv(HERE/f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
