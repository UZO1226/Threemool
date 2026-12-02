"""Evaluate schedule-matched 12-day and 83-day training with the same physical cost learner."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

import collect

contrast = collect.contrast
prior = collect.prior
spec = importlib.util.spec_from_file_location("physical_controller", collect.HERE.parent / "e420" / "controller.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
PROJECT = "e422_expanded_cost_policy"


def load(root, seed, world, first_batch=False):
    records = {k:[] for k in prior.Case.__annotations__}
    directory = root / collect.PROJECT / f"s{seed}" / world
    files = [directory / "batch_0.npz"] if first_batch else sorted(directory.glob("batch_*.npz"))
    for file in files:
        with np.load(file) as source:
            assert np.array_equal(source["masks"], contrast.ALLOWED)
            for name in records:
                records[name].append(source[name])
    arrays = {k:np.concatenate(v, axis=1 if k in ("actions", "sensors", "paths") else 0) for k,v in records.items()}
    order = np.lexsort((arrays["member"], arrays["day"]))
    for k in arrays:
        arrays[k] = arrays[k][:, order] if k in ("actions", "sensors", "paths") else arrays[k][order]
    reachable = arrays["paths"]
    # The learner indexes by the four-bit schedule. A third high action is budget-ineligible.
    dense = np.full((16, *reachable.shape[1:]), np.nan)
    dense[contrast.ALLOWED] = reachable
    arrays["paths"] = dense
    case = prior.Case(**arrays)
    count = 12 if first_batch else 83
    assert len(case.day) == 5*count and len(set(case.day)) == count
    np.testing.assert_array_equal(case.member, np.tile(np.arange(5), count))
    return case


def verify_sparse(cases, keep, evaluation, expected):
    from dataclasses import replace

    sparse = {}
    for w,c in cases.items():
        paths = c.paths.copy()
        paths[np.setdiff1d(np.arange(16), contrast.ALLOWED)] = np.nan
        sensors, actions = c.sensors.copy(), c.actions.copy()
        sensors[14] = np.nan
        actions[14] = np.nan
        sparse[w] = replace(c, paths=paths, sensors=sensors, actions=actions)
    full = contrast.fit(cases, keep, True)
    reduced = contrast.fit(sparse, keep, True)
    assert controller.snapshot(full) == controller.snapshot(reduced)
    assert json.loads(json.dumps(controller.snapshot(full))) == expected
    for w,c in evaluation.items():
        rows = np.arange(len(c.day))
        np.testing.assert_array_equal(contrast.route(full, c, rows), contrast.route(reduced, c, rows))
    return full


def preview12(root, seed):
    frozen = {w:load(root, seed, w, first_batch=True) for w in prior.pi.WORLDS}
    check = {w:prior.load(root, seed, "check", w) for w in prior.pi.WORLDS}
    days = frozen["raw"].day
    np.testing.assert_array_equal(days, frozen["refit"].day)
    keep = prior.policy.eligible(days, check["raw"].day, False)
    assert keep.all()
    fitted = contrast.fit(frozen, keep, True)
    records = []
    for w,c in check.items():
        rows = np.arange(len(c.day))
        mask = contrast.route(fitted, c, rows)
        trace = c.paths[mask, rows]
        base = contrast.physical(c.neutral).mean(axis=0)
        for end, delta, ref in zip(prior.capacity.ENDS, contrast.physical(trace).mean(axis=0)-base, base):
            saving = -100*delta[0]/ref[0]
            safe = bool((delta[1:]<=prior.capacity.LIMIT[1:]+1e-9).all())
            records.append(dict(seed=seed, cohort="frozen12", world=w, end=end, changed=int((mask>0).sum()),
                                saving_pct=saving, safe=safe, half=safe and saving>=.5,
                                **dict(zip(prior.capacity.report.MEASURES, delta))))
    dest = root / PROJECT / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(dest/"preview_frozen12.csv", index=False)
    print(seed, "verified matched 12-day training on saved branches", flush=True)


def run(root, seed, smoke):
    original = {w:prior.load(root, seed, "fit", w) for w in prior.pi.WORLDS}
    evaluation = {w:prior.load(root, seed, "check", w) for w in prior.pi.WORLDS}
    test_days = evaluation["raw"].day
    old_dir = root / controller.PROJECT / f"s{seed}"
    rules = pd.read_csv(old_dir / "rules.csv").query('method=="water_air" and stage=="check"')
    expected = json.loads(rules.iloc[0].model)
    original_days = original["raw"].day
    keep = prior.policy.eligible(original_days, test_days, False)
    assert keep.all()
    reference = verify_sparse(original, keep, evaluation, expected)
    for w,c in evaluation.items():
        rows = np.arange(len(c.day))
        selected = contrast.route(reference, c, rows)
        with np.load(old_dir / f"check_{w}_water_air.npz") as old:
            np.testing.assert_array_equal(selected, old["mask"])
            np.testing.assert_array_equal(c.paths[selected, rows], old["trace"])
    if smoke:
        print(seed, "verified 11-of-16 training identity and two-plant historical deployment", flush=True)
        return
    frozen = {w:load(root, seed, w) for w in prior.pi.WORLDS}
    for key in ("day", "member", "code"):
        np.testing.assert_array_equal(getattr(frozen["raw"], key), getattr(frozen["refit"], key))
    days = frozen["raw"].day
    broad = prior.policy.eligible(days, test_days, False)
    assert broad.all()
    narrow = broad & np.isin(days, original_days)
    np.testing.assert_array_equal(days[narrow], original_days)
    study = prior.pi.HistoricalStudy(seed, root / PROJECT)
    hashes = prior.gate.hashes(study.checkpoint)
    records, fitted = [], []
    for name, training, valid in (("historical12", original, keep), ("frozen12", frozen, narrow), ("frozen83", frozen, broad)):
        model = reference if name == "historical12" else contrast.fit(training, valid, True)
        fitted.append(dict(seed=seed, cohort=name, days=len(set(training["raw"].day[valid])),
                           active_paths=int((training["raw"].code[valid]>0).sum()), feasible=model.prices is not None,
                           lp_saving=model.prices.score if model.prices is not None else None,
                           model=json.dumps(controller.snapshot(model), separators=(",", ":"))))
        for w,c in evaluation.items():
            if name == "historical12":
                with np.load(old_dir / f"check_{w}_water_air.npz") as old:
                    trace, mask = old["trace"], old["mask"]
            else:
                trace, mask = controller.replay(study, "check", w, c, [model], np.zeros(len(c.day), int))
                prior.pi.publish(study.out / f"{name}_{w}.npz", day=c.day, member=c.member, code=c.code, mask=mask, trace=trace)
            base = contrast.physical(c.neutral).mean(axis=0)
            for end, delta, ref in zip(prior.capacity.ENDS, contrast.physical(trace).mean(axis=0)-base, base):
                saving = -100 * delta[0] / ref[0]
                safe = bool((delta[1:] <= prior.capacity.LIMIT[1:]+1e-9).all())
                records.append(dict(seed=seed, cohort=name, world=w, end=end, changed=int((mask>0).sum()),
                                    saving_pct=saving, safe=safe, half=safe and saving>=.5,
                                    **dict(zip(prior.capacity.report.MEASURES, delta))))
    assert hashes == prior.gate.hashes(study.checkpoint)
    pd.DataFrame(fitted).to_csv(study.out / "rules.csv", index=False)
    scored = pd.DataFrame(records)
    early = study.out / "preview_frozen12.csv"
    if early.exists():
        columns = ["world", "end"]
        pd.testing.assert_frame_equal(scored.query('cohort=="frozen12"').set_index(columns).sort_index(),
                                      pd.read_csv(early).set_index(columns).sort_index(), atol=1e-8, rtol=0)
    scored.to_csv(study.out / "metrics.csv", index=False)
    print(seed, "verified all three training cohorts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--preview12", action="store_true")
    args = p.parse_args()
    if args.preview12:
        if args.seed is None:
            p.error("the fixed 12-day preview requires a seed")
        preview12(args.root, args.seed)
    elif args.seed is not None:
        run(args.root, args.seed, args.smoke)
    else:
        for name in ("rules", "metrics"):
            table = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv") for s in range(10, 15)])
            table.to_csv(collect.HERE / f"{name}.csv", index=False)
            if name == "metrics":
                table.groupby(["cohort", "seed"]).half.all().to_csv(collect.HERE / "by_seed.csv")
