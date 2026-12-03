"""Test common period prices and coordinated choices among equally priced feedback rules."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e583 import priced

grouped = priced.grouped
PROGRAMS = grouped.authority.PROGRAMS


def data(root, seed, stage):
    cases = [grouped.load_run(root, seed, stage, world) for world in priced.past.dose.pi.WORLDS]
    for field in (0, 1):
        np.testing.assert_array_equal(cases[0][field], cases[1][field])
    effects = np.concatenate([c[-1] for c in cases], axis=2).swapaxes(0, 1)
    cost = (effects*len(effects)-priced.TARGET)/priced.SCALE
    return cases, effects, cost.reshape(*cost.shape[:2], 16)


def optimize(effects, allowed):
    recipients, programs = [], []
    for i, permits in enumerate(allowed):
        ids = np.flatnonzero(permits)
        _, distinct = np.unique(effects[i, ids].reshape(len(ids), -1), axis=0, return_index=True)
        ids = ids[np.sort(distinct)]
        recipients.extend([i]*len(ids))
        programs.extend(ids)
    r, p = np.asarray(recipients), np.asarray(programs)
    picked, savings = grouped.bound.optimize(np.arange(len(effects)), r, effects[r, p], False, solver_options=grouped.OPTIONS)
    return None if picked is None else p[picked], savings


def run(root, seed, pilot):
    stages = ("fit", "check")
    tables = {s: data(root, seed, s) for s in stages}
    weights = {s: priced.prices(table[2]) for s, table in tables.items()}
    ref = pd.read_csv(grouped.authority.HERE/"bounds.csv").query("seed==@seed and group=='all' and scope=='shared'").set_index("stage")
    bounds, metrics, choices, prices = [], [], [], []
    for stage, (cases, effects, cost) in tables.items():
        r = np.arange(len(effects))
        day, member = cases[0][:2]
        nz = np.count_nonzero(PROGRAMS, axis=1)
        air = effects[..., 0].max(2)*len(r)
        for src, weights_used in (("equal", np.ones(16)/16), ("target", weights[stage]),
                                  ("transfer", weights["check" if stage == "fit" else "fit"])):
            values = cost @ weights_used
            allowed = values-values.min(1)[:, None] <= 1e-8
            pick = np.array([min(np.flatnonzero(a), key=lambda p: (round(float(air[i,p]), 8), nz[p], p))
                             for i, a in enumerate(allowed)])
            free = np.ones_like(allowed)
            tied, tied_saving = optimize(effects, allowed)
            price_rows = dict(seed=seed, stage=stage, source=src, **{f"w{i}": w for i, w in enumerate(weights_used)})
            prices.append(price_rows)
            selected = [("local", pick, None), ("ties", tied, tied_saving)]
            if src == "target":
                best, best_saving = optimize(effects, free)
                assert np.isfinite(best_saving) == ref.loc[stage, "water"]
                if best is not None:
                    np.testing.assert_allclose(best_saving, ref.loc[stage, "saving"], atol=2e-7, rtol=0)
                selected.append(("free", best, best_saving))
            for mode, ids, opt in selected:
                common = dict(seed=seed, stage=stage, source=src, mode=mode)
                operations = []
                if ids is not None:
                    for world, c in zip(priced.past.dose.pi.WORLDS, cases):
                        masks = c[2][ids, r]
                        trace = c[3][masks, r]
                        operations.extend(priced.past.budget.measures(trace, c[4], dict(**common, world=world)))
                    metrics.extend(operations)
                    choices.extend(dict(**common, day=d, member=m, program=p) for d, m, p in zip(day, member, ids))
                safe = bool(operations) and all(v["water"] for v in operations)
                saving = min(v["saving"] for v in operations) if operations else np.nan
                if opt is not None:
                    assert safe == np.isfinite(opt)
                    if safe:
                        np.testing.assert_allclose(saving, opt, atol=2e-7, rtol=0)
                bounds.append(dict(**common, water=safe, half=safe and saving>=.5-1e-8, saving=saving,
                                   tied_physical=sum(len(np.unique(e[a].reshape(a.sum(), -1), axis=0)) > 1 for e,a in zip(effects, allowed))))
        if pilot:
            return
    dest = root/"e585_period_wide_prices"/f"s{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    for name, rows in (("bounds", bounds), ("metrics", metrics), ("choices", choices), ("prices", prices)):
        pd.DataFrame(rows).to_csv(dest/f"{name}.csv", index=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root, a.seed, a.pilot)
    else:
        for name in ("bounds", "metrics", "choices", "prices"):
            files = [a.root/"e585_period_wide_prices"/f"s{s}"/f"{name}.csv" for s in range(10, 15)]
            pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files]).to_csv(HERE/f"{name}.csv", index=False)
