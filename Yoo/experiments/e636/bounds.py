"""Find feasible path assignments when the actual e632 prefix is frozen."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e625 import first


def run(root, pilot):
    decisions = pd.read_csv(HERE.parent/"e632/decisions.csv").query("mode=='both'")
    known = pd.read_csv(HERE.parent/"e635/metrics.csv").set_index(first.KEY+["method", "end"])
    pairs = pd.read_csv(HERE.parent/"e634/pairs.csv").set_index(first.KEY+first.ID)
    full = pd.read_csv(first.prefix.HERE/"bounds.csv").query("locked==0 and not correction").set_index(first.KEY)
    bounds, metrics, witness = [], [], []
    for key, group in decisions.groupby(first.KEY):
        seed, stage, world = key
        if pilot and seed != 11:
            continue
        with np.load(root/first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
            tr, off, code = f["original"], f["neutral"], f["code"]
            index = pd.MultiIndex.from_arrays([f["day"], f["member"]], names=first.ID)
        selected = group.set_index(first.ID).loc[index, "rank"].to_numpy()
        rr = np.arange(len(code))
        start = np.where(code, 15+6*((code-1)//3), 0)
        flows = np.stack([tr[:, rr, start+j, 0].T for j in range(3)], axis=2)
        equal = flows == flows[rr, selected][:, None]
        unchanged = equal.all(axis=2)
        for a, r in enumerate(selected):
            np.testing.assert_array_equal(tr[unchanged[a], a], np.broadcast_to(tr[r,a], tr[unchanged[a],a].shape))
            day, member = index[a]
            t = start[a]+2
            same_prefix = equal[a, :, :2].all(axis=1)
            subset = tr[same_prefix, a]
            np.testing.assert_array_equal(subset[:, :t], np.broadcast_to(tr[r,a,:t], subset[:, :t].shape))
            available = np.unique(subset[:, t, 0])
            ident = (*key, day, member)
            assert (ident in pairs.index) == (len(available) > 1)
            if ident in pairs.index:
                pair = pairs.loc[ident]
                np.testing.assert_array_equal(available, tr[[int(pair.low_rank), int(pair.high_rank)], a, t, 0])
        cost = first.prefix.step.capacity.contributions(tr, off)
        direct = []
        for end in first.ENDS:
            base = first.costs(off, end)
            delta = np.stack([first.costs(path, end)-base for path in tr], axis=1)
            expected = known.loc[(*key, "original", end), first.FIELDS].to_numpy(float)
            np.testing.assert_allclose(delta[rr,selected].mean(axis=0), expected, atol=1e-8, rtol=0)
            delta[..., 0] *= 100 / base[:, 0].mean()
            direct.append(delta/len(rr))
        direct = np.concatenate(direct, axis=2)
        chosen_first = np.argsort(np.arange(tr.shape[0])[None, :] != selected[:, None], axis=1, kind="stable")
        for locked in (2, 1, 0):
            allowed = equal[:, :, :locked].all(axis=2)
            ranks = np.where(allowed, np.arange(tr.shape[0]), selected[:, None])
            restricted = cost[rr[:, None], ranks]
            ids, n = first.prefix.omissions.solve(restricted, ~unchanged[rr[:, None], ranks])
            check = first.verify.replacements(direct[rr[:, None], chosen_first], allowed[rr[:, None], chosen_first],
                                              ~unchanged[rr[:, None], chosen_first])
            assert check == n
            feasible = ids is not None
            ceilings = -restricted[..., 0].min(axis=1).sum(axis=0)
            tag = dict(zip(first.KEY, key)) | dict(locked=locked)
            bounds.append(tag | dict(feasible=feasible, min_changed=n, day_air_only=ceilings[0],
                                     morning_air_only=ceilings[1]))
            for j, end in enumerate(first.ENDS):
                assert known.loc[(*key, slice(None), end), "saving"].max() <= ceilings[j]+1e-8
            if locked == 0:
                assert feasible == full.loc[key, "feasible"]
            if not feasible:
                continue
            pick = ranks[rr, ids]
            assert allowed[rr, pick].all() and (~unchanged[rr, pick]).sum() == n
            for end in first.ENDS:
                base = first.costs(off, end).mean(axis=0)
                delta = first.costs(tr[pick, rr], end).mean(axis=0)-base
                saving = -100 * delta[0]/base[0]
                assert saving >= .5-1e-8 and (delta[1:] <= np.array([0, 0, .05])+1e-8).all()
                metrics.append(tag | dict(end=end, saving=saving) | dict(zip(first.FIELDS, delta)))
            for (day, member), old, new in zip(index, selected, pick):
                witness.append(tag | dict(day=day, member=member, original=old, chosen=new))
    frame = pd.DataFrame(bounds)
    cuts = frame.pivot(index=first.KEY, columns="locked", values="min_changed").fillna(np.inf)
    assert (cuts[0] <= cuts[1]).all() and (cuts[1] <= cuts[2]).all()
    seeds = frame.groupby(["locked", "seed", "stage"]).feasible.all().unstack("stage")
    seeds["joint"] = seeds.all(axis=1)
    print(seeds.groupby("locked").sum())
    if not pilot:
        for name, rows in (("bounds", frame), ("by_seed", seeds.reset_index()), ("metrics", metrics), ("witness", witness)):
            pd.DataFrame(rows).to_csv(HERE/f"{name}.csv", index=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    run(args.root, args.pilot)
