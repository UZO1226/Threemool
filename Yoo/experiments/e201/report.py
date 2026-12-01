"""Compare shielded and unshielded policies under matched air or quality."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e200"))
import compare

PAIRS = (("shield_selector", "shield_actor"), ("shield_actor", "actor"),
         ("shield_selector", "selector"), ("selector", "actor"))


def minimum_air(points, caps):
    caps = np.asarray(caps, dtype=float)
    result = linprog(points[:, 0] / 1000, A_ub=points[:, 1:].T, b_ub=caps,
                     A_eq=[np.ones(len(points))], b_eq=[1], bounds=(0, None),
                     method="highs", options={"primal_feasibility_tolerance": 1e-10,
                                             "dual_feasibility_tolerance": 1e-10})
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    assert abs(result.x.sum() - 1) < 1e-9 and min(result.x) >= -1e-9
    assert np.all((result.x @ points)[1:] <= caps + 1e-7)
    return result.x


def summarize(root, out):
    operating, budget_rows, witness_rows, minima, contrasts = [], [], [], [], []
    state_matches = []
    for world in ("raw", "refit"):
        for prefix in (108, 148):
            for seed in range(10, 15):
                keys = dict(model=world, prefix=prefix, seed=seed)
                old = compare.inputs(root.parent / "e199", world, prefix, seed)
                sets = {arm: old[arm] for arm in ("actor", "selector")}
                folder = f"p{prefix}_s{seed}"
                for arm in ("actor", "selector"):
                    name = "shield_" + arm
                    pts = []
                    for value in compare.VALUES[arm]:
                        with np.load(root / world / folder / f"{name}_{value}.npz") as z:
                            with np.load(root.parent / "e199" / world / folder / f"{arm}_{value}.npz") as src:
                                for key in ("day", "member"):
                                    np.testing.assert_array_equal(z[key], src[key])
                            a, n, d = z["air"], z["nh4"], z["max_do"]
                            assert a.shape == n.shape == d.shape == (200, 95)
                            assert all(np.isfinite(x).all() for x in (a,n,d))
                            assert min(a.ravel()) >= 0 and max(a.ravel()) <= 9000
                            prop, flags = z["proposed_air"], z["intervened"]
                            assert np.all(np.abs(a[~flags]-prop[~flags]) < 1e-7)
                            point = [a.sum(1).mean()/4, 15*(n>4).sum(1).mean(), 15*(d>2).sum(1).mean()]
                            operating.append(dict(**keys, arm=name, value=value, air=point[0], nh=point[1],
                                                  do=point[2], cost=(point[1]+point[2])/15,
                                                  proposal_air=prop.sum(1).mean()/4, intervention=flags.mean()))
                            pts.append(point)
                    sets[name] = np.array(pts)
                with (np.load(root/world/folder/"shield_actor_1000.npz") as a,
                      np.load(root/world/folder/"shield_selector_0.npz") as b):
                    diff = np.abs(a["proposed_air"][:,0] - b["proposed_air"][:,0]) > 1e-6
                    equal = np.abs(a["air"][:,0] - b["air"][:,0]) <= 1e-6
                    state_matches.append(dict(**keys, resets=len(diff), different=int(diff.sum()),
                                              equal_after=int((diff & equal).sum())))
                caps = sets["actor"][2, 1:]
                air_best = {}
                for arm, pts in sets.items():
                    w = minimum_air(pts, caps)
                    value = w @ pts if w is not None else np.full(3, np.nan)
                    air_best[arm] = value[0]
                    minima.append(dict(**keys, arm=arm, cap_nh=caps[0], cap_do=caps[1],
                                       feasible=w is not None, air=value[0], nh=value[1], do=value[2],
                                       weights=compare.encode(w) if w is not None else ""))
                for left, right in PAIRS:
                    for candidate, reference in ((left,right),(right,left)):
                        ids = dict(**keys, candidate=candidate, reference=reference)
                        c, r = sets[candidate], sets[reference]
                        low = max(min(c[:,0]), min(r[:,0]))
                        high = min(max(c[:,0]), max(r[:,0]))
                        eligible = high-low >= 3000
                        flags = []
                        if eligible:
                            for fraction in (.25,.5,.75):
                                target = low + fraction*(high-low)
                                loc = dict(**ids, fraction=fraction, air=target)
                                res, rows = compare.compare(c,r,target)
                                budget_rows.append(dict(**loc, **res))
                                witness_rows.extend(dict(**loc, **row) for row in rows)
                                flags.append(res["joint"])
                        a, b = air_best[candidate], air_best[reference]
                        feasible = np.isfinite(a) and np.isfinite(b)
                        contrasts.append(dict(**ids, width=max(0.,high-low), eligible=eligible,
                                              joint=all(flags) if eligible else None,
                                              cand_feasible=np.isfinite(a), ref_feasible=np.isfinite(b),
                                              dual_eligible=feasible, delta_air=a-b,
                                              dual_win=(a<b-1e-6) if feasible else None))
    df = pd.DataFrame(contrasts)
    decisions = []
    for (c,r,p), group in df.groupby(["candidate","reference","prefix"]):
        for name, eligible, win in (("air_matched","eligible","joint"),
                                    ("quality_matched","dual_eligible","dual_win")):
            complete = yes = no = 0
            for _, pair in group.groupby("seed"):
                assert len(pair)==2 and set(pair.model)=={"raw","refit"}
                known = pair[pair[eligible]]
                complete += len(known)==2
                yes += len(known)==2 and known[win].all()
                no += (known[win]==False).any()
            upper = 5-no
            label = "support" if yes>=4 else "reject" if upper<=2 else "below" if upper==3 else "insufficient"
            decisions.append(dict(candidate=c, reference=r, prefix=p, test=name,
                                  comparable=complete, win=yes, possible_max=upper, verdict=label))
    for file, rows in (("points",operating), ("initial_matches",state_matches), ("minima",minima), ("budgets",budget_rows),
                       ("witnesses",witness_rows), ("contrasts",contrasts), ("decisions",decisions)):
        pd.DataFrame(rows).to_csv(out / f"{file}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.root,args.output)
