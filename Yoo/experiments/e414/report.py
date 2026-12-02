"""Reconstruct one-deviation outcomes, paired rankings, and joint bounds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import deviation

policy = deviation.policy
capacity = policy.capacity
physical = capacity.report.physical
MEASURES = capacity.report.MEASURES
TOL = 1e-8


def compare(values, risk_difference):
    if (np.abs(values) <= TOL).all():
        return "equal", "equal"
    if (values <= TOL).all():
        winner = "alternative"
    elif (values >= -TOL).all():
        winner = "reference"
    else:
        return "mixed", "mixed"
    score = "alternative" if risk_difference < 0 else "reference"
    agreement = "tie" if risk_difference == 0 else ("agree" if score == winner else "disagree")
    return winner, agreement


def read_cell(root, seed, stage, world, events, fixed):
    case = policy.load(root, seed, stage, world, "off")
    reference = case.paths[policy.model.mag.MENU.index("cut")]
    active = case.code > 0
    paths = [reference]
    tag = dict(seed=seed, stage=stage, world=world)
    for slot in range(4):
        f = root/deviation.PROJECT/f"s{seed}"/f"{stage}_{world}_{slot}.npz"
        with np.load(f) as data:
            for key in ("day","member","code"):
                np.testing.assert_array_equal(data[key], getattr(case, key))
            alt, actions = data["trace"], data["actions"]
        paths.append(alt)
        changes = [physical(alt, end) - physical(reference, end) for end in capacity.ENDS]
        rows = np.flatnonzero(active)
        for i in rows:
            low, high, ref_risk, alt_risk, guarded = actions[i]
            assert low <= high and guarded in (low, high)
            kind = "unchanged" if low == high else ("skip_cut" if high == guarded else "allow_raise")
            if kind == "unchanged":
                assert ref_risk == alt_risk and not changes[-1][i].any()
            winner, agreement = compare(changes[-1][i, :3], alt_risk-ref_risk)
            measures = {f"{key}_{end}": val for end, change in zip(capacity.ENDS, changes)
                        for key, val in zip(MEASURES, change[i])}
            events.append(dict(**tag, day=case.day[i], member=case.member[i], slot=slot+1, kind=kind,
                               first_air=(high-low)*.25, risk_difference=alt_risk-ref_risk,
                               preferred=winner, agreement=agreement, **measures))
    paths = np.stack(paths)
    for choice, path in enumerate(paths):
        for end in capacity.ENDS:
            base = physical(case.neutral, end).mean(0)
            diff = physical(path, end).mean(0) - base
            pct = -100*diff[0]/base[0]
            safe = (diff[1:] <= capacity.LIMIT[1:]+1e-9).all()
            fixed.append(dict(**tag, choice=choice, end=end, saving_pct=pct, safe=safe,
                              half=safe and pct>=.5, **dict(zip(MEASURES,diff))))
    return case.day, case.member, paths, case.neutral, capacity.contributions(paths, case.neutral)


def report(root, seeds):
    tables = ([], [], [], [])
    events, fixed = [], []
    previous = pd.read_csv(policy.HERE/"metrics.csv").query('method=="cut"').set_index(["seed","stage","world","end"])
    for seed in seeds:
        for stage in ("fit","check"):
            cells = {world: read_cell(root, seed, stage, world, events, fixed) for world in deviation.pi.WORLDS}
            tag = dict(seed=seed, stage=stage)
            capacity.evaluate(cells, "paired_member", tag, tables)
            for world, cell in cells.items():
                capacity.evaluate({world: cell}, "free", tag, tables)
    metrics = pd.DataFrame(fixed)
    baseline = metrics.query("choice==0").set_index(["seed","stage","world","end"])
    ref = previous.loc[baseline.index]
    np.testing.assert_allclose(baseline[["saving_pct",*MEASURES]], ref[["saving_pct",*MEASURES]], rtol=0, atol=TOL)
    np.testing.assert_array_equal(baseline.half, ref.half)
    bounds = pd.DataFrame(tables[0])
    for result in bounds.itertuples():
        subset = metrics.query("seed==@result.seed and stage==@result.stage")
        if result.mode == "free":
            subset = subset[subset.world==result.worlds]
        for _, group in subset.groupby("choice"):
            if group.safe.all():
                assert result.feasible and result.exact >= group.saving_pct.min()-1e-7
    for (seed, stage), alternatives in bounds.groupby(["seed","stage"]):
        paired = alternatives.query('mode=="paired_member"').iloc[0]
        if paired.feasible:
            individual = alternatives.query('mode=="free"')
            assert individual.feasible.all() and individual.exact.min() >= paired.exact-1e-7
    result = dict(events=pd.DataFrame(events), fixed=metrics, bounds=bounds, witness=pd.DataFrame(tables[1]),
                  metrics=pd.DataFrame(tables[2]), minima=pd.DataFrame(tables[3]))
    grouped = bounds.groupby(["mode","stage","seed"]).half.all()
    result["by_seed"] = grouped.rename("half").reset_index()
    print(grouped.groupby(["mode","stage"]).sum().to_string(), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    args = p.parse_args()
    outputs = report(args.root, [args.seed] if args.seed else range(10,15))
    if not args.seed:
        for name, table in outputs.items():
            table.to_csv(deviation.HERE/(name+".csv"), index=False)
