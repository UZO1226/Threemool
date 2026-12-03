"""Read saved physical paths and independently audit the choices and their outcomes."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e581.verify import integrate
from e590.verify import scalar_case
from e592.verify import match
from e601 import augmented as aug


def verify(root):
    read = aug.part.read
    log = read(HERE / "decisions.csv")
    old = read(aug.HERE / "decisions.csv").query("method == 'natural'")
    after = read(aug.part.late.HERE / "decisions.csv").query("method == 'after'")
    history = aug.donors(root, "natural")
    metrics = read(HERE / "metrics.csv").set_index(["seed","stage","world","method","end"])
    check = log.query("stage == 'check'").groupby(["method","parent"])
    assert check[["col","threshold","left","right","cutoff"]].nunique().le(1).all().all()
    activity = []
    n = 0
    for (seed,stage,world), rows in log.groupby(["seed","stage","world"]):
        (day,member,routes,paths,off),code,parent = scalar_case(root,seed,stage,world)
        index = pd.MultiIndex.from_arrays([day,member],names=["day","member"])
        def aligned(frame):
            sub = frame.query("seed == @seed and stage == @stage and world == @world",
                              local_dict=dict(seed=seed,stage=stage,world=world))
            return sub.set_index(["day","member"]).reindex(index)
        prior = aligned(after)
        natural = aligned(old)["tail"].fillna(0).to_numpy(int)
        rr = np.arange(len(day))
        active = rr[code != 0]
        masks = routes[27 + aug.part.late.options(prior.program.fillna(0).to_numpy(int)),rr[:,None]]
        reference_air = paths[masks[rr,natural],rr,:,0]
        for method,group in rows.groupby("method"):
            selected = aligned(group)
            assert selected["tail"].notna().sum() == len(active)
            supported = np.zeros(len(day),bool)
            labels = np.zeros(len(day),int)
            for r in active:
                row = selected.iloc[r]
                date = pd.Timestamp(str(day[r] if stage == "fit" else min(day)))
                cutoff = date - pd.Timedelta(days=date.weekday())
                assert pd.Timestamp(row.cutoff) == cutoff
                assert pd.isna(row.latest) or pd.Timestamp(row.latest) + pd.Timedelta(days=1) < cutoff
                past = history[(history.parent == parent[r]) & (pd.to_datetime(history.day) + pd.Timedelta(days=1) < cutoff)]
                supported[r] = all(past[past.world == w].day.nunique() >= 2 for w in ("raw","refit"))
                assert supported[r] == row.natural_support and row.parent == parent[r]
                use_left = row.col < 0 or prior.iloc[r][aug.part.FIELDS[int(row.col)]] <= row.threshold
                labels[r] = int(row.left if use_left else row.right)
                assert labels[r] == row["tail"]
            if stage == "check" and method == "scarce":
                np.testing.assert_array_equal(labels,natural)
            trace = paths[masks[rr,labels],rr]
            changed = (trace[:,:,0] != reference_air).any(axis=1)
            activity.append(dict(seed=seed,stage=stage,world=world,method=method,active=len(active),
                                 changed=changed.sum(),unsupported_changes=(changed & ~supported).sum()))
            for end in (95,120,191):
                base = integrate(off,end)
                match(integrate(trace,end),base,metrics.loc[seed,stage,world,method,end])
                n += 1
                if method == "frequency":
                    average = np.zeros(4)
                    for date in np.unique(day):
                        ix = rr[day == date]
                        pos = np.flatnonzero(code[ix] != 0)
                        outcomes = []
                        for perm in set(permutations(labels[ix[pos]])):
                            assignment = labels[ix].copy()
                            assignment[pos] = perm
                            outcomes.append(integrate(paths[masks[ix,assignment],ix],end))
                        average += len(ix) / len(day) * np.mean(outcomes,axis=0)
                    match(average,base,metrics.loc[seed,stage,world,"shuffle",end])
                    n += 1
    assert n == len(metrics) == 180
    pd.DataFrame(activity).to_csv(HERE / "activity.csv",index=False)
    print(f"Verified {len(log)} choices and {n} endpoints")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
