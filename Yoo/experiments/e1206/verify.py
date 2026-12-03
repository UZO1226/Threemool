"""Independently reconstruct every daily point and replay both directions by enumeration."""
import numpy as np
import pandas as pd

from coverage import ARMS, MODES, OUT, SCALES, TABLES, WORLDS, source, HERE
import json


def valid(x, y):
    return all(c[0] <= b[0]*.99 and c[1] <= b[1] and c[2] <= b[2] for c, b in zip(x, y))


def main():
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    banned = set(split["val"]+split["test"])
    for start in [21, 49, 77, 105, 133, 161]:
        banned.update(split["train"][start:start+7])
    days = [d for d in split["train"][148:188] if d not in banned]
    db = np.load(OUT/"daily.npz")
    np.testing.assert_equal(db["days"], days)
    data = db["daily"]
    assert len(days) == 33
    rows = pd.read_csv(TABLES/"choices.csv").set_index(["arm","shield","seed","reference"],verify_integrity=True)
    summary = pd.read_csv(TABLES/"coverage.csv").set_index(["shield","seed","arm"],verify_integrity=True)
    checked = 0
    for m, mode in enumerate(MODES):
        for seed in range(8):
            for a, arm in enumerate(ARMS):
                for s, scale in enumerate(SCALES):
                    for w, world in enumerate(WORLDS):
                        with np.load(source(arm,seed,world,mode,scale)) as z:
                            idx = np.isin(z["day"],days)
                            # Replace the episode-first reduction by a day-wide sum of five members.
                            block = [z[k][idx].reshape(33,5,95) for k in ("air","v_nh4","v_do")]
                            values = np.stack([block[0].sum((1,2),dtype=float)/20,
                                               block[1].sum((1,2))*3,block[2].sum((1,2))*3],axis=1)
                            np.testing.assert_allclose(data[a,m,seed,s,w],values,rtol=0,atol=1e-7)
            for a, arm in enumerate(ARMS):
                early = data[:,m,seed,:,:,:16].mean(axis=3)
                late = data[:,m,seed,:,:,16:].mean(axis=3)
                n = selected = passed = 0
                for j, ref in enumerate(early[1-a]):
                    key = (arm,mode,seed,SCALES[j])
                    diffs = (early[1-a]-ref).reshape(5,6)
                    if any(max(d)<=0 and min(d)<0 for d in diffs):
                        assert key not in rows.index
                        continue
                    n += 1
                    row = rows.loc[key]
                    ranks = sorted((max(x[:,0]/ref[:,0]),i) for i,x in enumerate(early[a]) if valid(x,ref))
                    ok = False
                    if ranks:
                        selected += 1
                        _, i = ranks[0]
                        assert int(row.chosen) == SCALES[i]
                        ok = valid(late[a,i],late[1-a,j])
                        passed += int(ok)
                    else:
                        assert pd.isna(row.chosen)
                    assert bool(row.success) == ok
                np.testing.assert_allclose(summary.loc[mode,seed,arm],[n,selected,passed,passed/n])
                checked += n
    assert len(rows) == checked and len(summary) == 32
    print("Verified all 320 sources, 33 allowed days, 32 seed-direction summaries and", checked,"frontier references.")


if __name__ == "__main__":
    main()
