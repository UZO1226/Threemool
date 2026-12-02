"""Learn both flow decisions from the history of delivered air and observed water responses."""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("physical_feedback", HERE.parent / "e426" / "feedback.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
contrast, prior, controller = base.contrast, base.prior, base.controller
PROJECT = "e429_delivered_history"
METHODS = ("probe", "updated")


def history(records):
    # First row of the time axis gives the last measurement preceding intervention.
    water = records[:, :, 1:].astype(np.float32).astype(float)
    n, steps = records.shape[0], records.shape[1] - 1
    assert 2 <= steps <= 5
    table = np.zeros((n, 5, 3))
    table[:, :steps, 0] = np.cumsum(records[:, 1:, 0] * .25, axis=1)
    table[:, :steps, 1:] = np.diff(water, axis=1)
    return np.column_stack((water[:, 0], table.reshape(n, 15)))


def augment(case, method):
    past = np.zeros((*case.sensors.shape[:2], 17))
    rows = np.flatnonzero(case.code)
    start = 12 + 6*((case.code[rows]-1)//3)
    for slot in range(4):
        width = 1 << slot
        steps = 2 + (slot if method == "updated" else 0)
        times = start[:, None] + np.arange(-1, steps)
        for prefix in range(width):
            trace = case.paths[prefix, rows[:, None], times]
            past[width - 1 + prefix, rows] = history(trace)
            for leaf in range(prefix, 16, width):
                np.testing.assert_array_equal(trace, case.paths[leaf, rows[:, None], times])
    return replace(case, sensors=np.concatenate([case.sensors, past], axis=-1))


def observe(method, t, log, rows, slots):
    assert len(log) == t
    result = np.empty((len(rows), 17))
    for slot in np.unique(slots):
        use = slots == slot
        start = t - slot - 2
        end = t if method == "updated" else start + 2
        record = np.stack([entry[rows[use]] for entry in log[start-1:end]], axis=1)
        result[use] = history(record)
    return result


def test():
    raw = np.array([[[0, 4, 1], [8, 5, 1], [12, 4, 3], [20, 5, 2]]], float)
    np.testing.assert_array_equal(history(raw)[0], [4,1,2,1,0,5,-1,2,10,1,-1,0,0,0,0,0,0])
    log = [row[None, :] for row in raw[0]]
    np.testing.assert_array_equal(observe("probe", 4, log, np.array([0]), np.array([1])), history(raw[:, :3]))
    np.testing.assert_array_equal(observe("updated", 4, log, np.array([0]), np.array([1])), history(raw))


def run(root, seed, smoke):
    source = root / controller.PROJECT / f"s{seed}"
    reference = pd.read_csv(source / "rules.csv").query('method=="water_air"').set_index(["stage","fold"])
    original = {w:prior.load(root, seed, "fit", w) for w in prior.pi.WORLDS}
    fit = {name:{w:augment(c, name) for w,c in original.items()} for name in METHODS}
    days = original["raw"].day
    study = prior.pi.HistoricalStudy(seed, root / PROJECT)
    hashes = prior.gate.hashes(study.checkpoint)
    metrics, rules = [], []
    for stage in ("fit","check"):
        current = original if stage == "fit" else {w:prior.load(root, seed, stage, w) for w in original}
        evaluation = fit if stage == "fit" else {name:{w:augment(c, name) for w,c in current.items()} for name in METHODS}
        test_days = current["raw"].day
        weeks = pd.DatetimeIndex(test_days).to_period("W").astype(str).to_numpy()
        assigned = np.full(len(weeks), -1)
        models = {name:[] for name in METHODS}
        for idx, fold in enumerate(np.unique(weeks) if stage == "fit" else ["all"]):
            use = weeks == fold if stage == "fit" else np.ones(len(weeks), bool)
            keep = prior.policy.eligible(days, test_days[use], stage == "fit")
            assigned[use] = idx
            old = contrast.fit(original, keep, True)
            assert json.loads(json.dumps(controller.snapshot(old))) == json.loads(reference.loc[(stage, fold), "model"])
            for name in METHODS:
                model = contrast.fit(fit[name], keep, True)
                if old.prices is not None:
                    np.testing.assert_array_equal(model.prices.weights, old.prices.weights)
                models[name].append(model)
                rules.append(dict(seed=seed,stage=stage,fold=fold,method=name,
                                  model=json.dumps(controller.snapshot(model), separators=(",", ":"))))
                if smoke:
                    assert not keep.all()
                    corrupt = {w:replace(c, paths=c.paths.copy(), neutral=c.neutral.copy(), sensors=c.sensors.copy())
                               for w,c in fit[name].items()}
                    for c in corrupt.values():
                        c.paths[:, ~keep] = np.nan
                        c.neutral[~keep] = np.nan
                        c.sensors[:, ~keep] = np.nan
                    assert controller.snapshot(model) == controller.snapshot(contrast.fit(corrupt, keep, True))
            if smoke:
                cut = {w:replace(c, sensors=c.sensors[:, :, :-17]) for w,c in fit["updated"].items()}
                assert controller.snapshot(old) == controller.snapshot(contrast.fit(cut, keep, True))
                for name in METHODS:
                    for w,c in evaluation[name].items():
                        controller.replay(study, stage, w, c, models[name], np.zeros(len(weeks),int),
                                          sensor_history=lambda *args: observe(name, *args))
                print(seed, "verified causal inputs, held-out labels, baseline and live replay", flush=True)
                return
        assert (assigned >= 0).all()
        for w in current:
            with np.load(source / f"{stage}_{w}_water_air.npz") as old:
                original_mask = old["mask"]
                original_trace = old["trace"]
            traces, masks = {}, {}
            for name in METHODS:
                case = evaluation[name][w]
                trace, mask = controller.replay(study, stage, w, case, models[name], assigned,
                                               sensor_history=lambda *args: observe(name, *args))
                prior.pi.publish(study.out / f"{stage}_{w}_{name}.npz", day=case.day, member=case.member,
                                 code=case.code, mask=mask, trace=trace)
                np.testing.assert_array_equal(mask != original_mask, (trace != original_trace).any(axis=(1,2)))
                traces[name], masks[name] = trace, mask
                for end in prior.capacity.ENDS:
                    neutral = base.verify_replays.physical(case.neutral,end)
                    delta = base.verify_replays.physical(trace,end)-neutral
                    saving = -100*delta[0]/neutral[0]
                    safe = bool((delta[1:] <= base.LIMIT[1:]+1e-9).all())
                    metrics.append(dict(seed=seed,stage=stage,world=w,method=name,end=end,saving_pct=saving,
                                        safe=safe,half=safe and saving >= .5,changed=int((mask!=original_mask).sum()),
                                        **dict(zip(base.verify_replays.MEASURES,delta))))
            np.testing.assert_array_equal(masks["probe"] != masks["updated"],
                                          (traces["probe"] != traces["updated"]).any(axis=(1,2)))
        print(seed, stage, "verified", flush=True)
    assert hashes == prior.gate.hashes(study.checkpoint)
    for name, records in (("rules",rules),("metrics",metrics)):
        pd.DataFrame(records).to_csv(study.out / f"{name}.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    test()
    if args.seed is not None:
        run(args.root, args.seed, args.smoke)
    else:
        source = args.root / PROJECT
        for name in ("metrics","rules"):
            all_rows = pd.concat([pd.read_csv(source / f"s{s}" / f"{name}.csv") for s in range(10,15)])
            all_rows.to_csv(HERE / f"{name}.csv", index=False)
            if name == "metrics":
                all_rows.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
                controller.six_conditions(all_rows).to_csv(HERE / "six_conditions.csv", index=False)
        paths = sorted(source.glob("s*/*.npz"))
        assert len(paths) == 40
        (HERE / "trajectories.sha256").write_text("".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(source)}\n" for p in paths))
