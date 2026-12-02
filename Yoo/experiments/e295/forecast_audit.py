"""Diagnose the air ranking and water filter of fixed, already operated daily controllers."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from inflow_update import ALLOWED, PARENT, PROJECT, STAGES, WORLDS
from air_timing import partition
from prescribe import LIMIT, by_date, objective
from profile_results import save_complete
from run_adjusted import PROJECT as ADJUSTED, await_path
from run_common import read_tables
from verify_common import choose
from verify_physical import physical

SOURCES = {"current_start": PARENT, "paired_change": ADJUSTED, "updated_inflow": PROJECT}
MODES = ("operated", "known_air", "known_water", "both_known")


def selections(pred, pvol, actual, avol):
    codes = {}
    for mode in MODES:
        use_air = mode in ("known_air", "both_known")
        use_water = mode in ("known_water", "both_known")
        cost = np.concatenate([(actual if use_air else pred)[..., :1],
                               (actual if use_water else pred)[..., 1:]], axis=-1)
        volume = avol if use_air else pvol
        assert np.isfinite(cost).all() and np.isfinite(volume).all()
        if use_air:
            assert (volume > 0).all()
        ids = objective(cost, volume)
        np.testing.assert_array_equal(ids, [choose(cost, volume, [i], False) for i in range(len(ids))])
        codes[mode] = ids
    return codes


def probe():
    pred = np.zeros((2, 1, 4, 4))
    real = pred.copy()
    pred[:, 0, :, 0] = [0, -1, 4, 5]
    real[:, 0, :, 0] = [0, 5, 4, 3]
    pred[1, 0, 1, 1] = 15
    real[0, 0, 3, 2] = 15
    volumes = np.ones((2, 1))
    ids = selections(pred, volumes, real, volumes)
    assert [ids[m].item() for m in MODES] == [3, 2, 2, 1]
    # A world-specific denominator changes the robust ranking.
    real[:, 0, :, 1:] = 0
    real[:, 0, :, 0] = [[0, 20, 6, 0], [0, 5, 10, 0]]
    first = selections(real, volumes, real, volumes)["both_known"]
    second = selections(real, volumes, real, np.array([[2.], [1.]]))["both_known"]
    assert first.item() == 2 and second.item() == 1
    zero_base = selections(real, np.array([[0.], [1.]]), real, volumes)
    assert zero_base["operated"].item() == zero_base["known_water"].item() == 0


def forecasts(root, rel, dates, method, stage):
    costs, volumes = [], []
    parent = root / PARENT / rel / "forecasts" / stage
    if method == "updated_inflow":
        with np.load(root / PROJECT / rel / stage / "raw/updated_inflow.npz") as run:
            np.testing.assert_array_equal(run["day"], np.repeat(dates, 5))
            weights = run["weights"]
    for i, d in enumerate(dates):
        if method == "current_start":
            with np.load(parent / f"{d}_choice.npz") as f:
                np.testing.assert_array_equal(f["day"], d)
                cost, volume = f["current_start_cost"], f["current_start_volume"]
        elif method == "paired_change":
            with np.load(root / ADJUSTED / rel / "plans" / stage / f"{d}.npz") as f:
                np.testing.assert_array_equal(f["day"], d)
                cost, volume = f["cost"], f["volume"]
        else:
            assert method == "updated_inflow"
            w = weights[i]
            assert np.all(w >= 0) and abs(w.sum()-1) < 1e-12
            cost, volume = [], []
            for world in WORLDS:
                with np.load(parent / f"{d}_current_start_{world}.npz") as f:
                    np.testing.assert_array_equal(f["day"], d)
                    cost.append((f["delta"] * (4*w[:,None,None,None])).mean(axis=(0,1)))
                    volume.append((f["volume"] * (4*w[:,None])).mean())
        costs.append(cost)
        volumes.append(volume)
    return np.stack(costs, axis=1), np.stack(volumes, axis=1)


def audit(root, seed, stage, wait=False):
    rel = Path(f"s{seed}")
    for name, source in SOURCES.items():
        for world in WORLDS:
            await_path(root / source / rel / stage / world / f"{name}.npz", wait)
    reference = root / PROJECT / rel / f"opportunity_{stage}.csv"
    await_path(reference, wait)
    reference = pd.read_csv(reference)
    actual = by_date(read_tables(root, seed, stage, False))
    days, avol = actual["day"], actual["volume"]
    keep = np.arange(len(days)) >= (20 if stage in ("early", "late") else 0)
    index = np.arange(len(days))
    metrics, diagnostic, phases = [], [], []
    for method, source in SOURCES.items():
        available = ALLOWED if method == "updated_inflow" else np.arange(22)
        pred, pvol = forecasts(root, rel, days, method, stage)
        pred = pred[:, :, available]
        true = actual["cost"][:, :, available]
        np.testing.assert_array_equal(true[:,:,0], np.zeros_like(true[:,:,0]))
        np.testing.assert_array_equal(pred[:,:,0], np.zeros_like(pred[:,:,0]))
        ids = selections(pred, pvol, true, avol)
        true_water = (true[...,1:] <= LIMIT).all(axis=(0,3))
        pred_water = (pred[...,1:] <= LIMIT).all(axis=(0,3))
        useful = true_water & (true[...,0] > 0).all(axis=0)
        positive = (pred[...,0] > 0).all(axis=0)
        for i in index[keep]:
            retained = useful[i] & pred_water[i]
            chosen = ids["operated"][i]
            diagnostic.append(dict(seed=seed, stage=stage, method=method, day=days[i],
                                   possible=useful[i].any(), passes_predicted_water=retained.any(),
                                   passes_predicted_air_and_water=(retained & positive[i]).any(),
                                   chosen_useful=useful[i, chosen], active=bool(chosen),
                                   chosen_water_failure=not true_water[i,chosen],
                                   chosen_air_failure=bool(chosen and not (true[:,i,chosen,0] > 0).all())))
        for mode, selected in ids.items():
            result = true[:, index, selected]
            if mode in ("known_water", "both_known"):
                assert (result[...,1:] <= LIMIT).all()
            if mode in ("known_air", "both_known"):
                assert (result[:,selected!=0,0] > 0).all()
            for j, world in enumerate(WORLDS):
                delta = result[j,keep].mean(axis=0)
                pct = 100 * delta[0] / avol[j,keep].mean()
                ok = pct >= .5 if stage in ("early", "late") else pct > 0
                if mode == "operated":
                    path = root / source / rel / stage / world / f"{method}.npz"
                    with np.load(path) as run:
                        np.testing.assert_array_equal(run["code"], np.repeat(available[selected],5))
                        np.testing.assert_array_equal(run["day"], np.repeat(days,5))
                        base_path = root / "e281_flow_memory" / rel / stage / world / "baseline.npz"
                        with np.load(base_path) as baseline:
                            segments = partition(run, baseline, available[selected], days, keep,
                                                 seed, stage, world, method)
                            np.testing.assert_allclose([s["total_m3"] for s in segments], result[j,keep,0],
                                                       rtol=0, atol=1e-9)
                            phases.extend(segments)
                    k, values = physical(path,stage)
                    keys, base = physical(root / "e281_flow_memory" / rel / stage / world / "baseline.npz",stage)
                    pd.testing.assert_index_equal(k, keys)
                    np.testing.assert_allclose(delta, (values-base)*[-1,1,1,1], rtol=0, atol=1e-9)
                if mode == "both_known":
                    label = "after_three_hours" if method == "updated_inflow" else "full"
                    row = reference[(reference.options==label) & (reference.world==world)].iloc[0]
                    np.testing.assert_allclose([pct,*delta[1:]],
                        row[["saving_pct","nh_minutes","do_minutes","mean_nh4"]].to_numpy(float), atol=1e-9,rtol=0)
                metrics.append(dict(seed=seed, stage=stage, method=method, mode=mode, world=world,
                                    saved_m3=delta[0], saving_pct=pct, nh_minutes=delta[1],
                                    do_minutes=delta[2], mean_nh4=delta[3], strong=bool(ok and (delta[1:]<=LIMIT).all())))
    return pd.DataFrame(metrics), pd.DataFrame(diagnostic), pd.DataFrame(phases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    probe()
    rows = [audit(args.root, seed, args.stage, args.wait) for seed in range(10,15)]
    out = args.root / PROJECT
    with (out / ".forecast_audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, group in zip(("forecast_substitution", "candidate_filter", "air_timing"), zip(*rows)):
            save_complete(pd.concat(group), out / f"{name}_{args.stage}.csv")
    print(args.stage, "all measured controllers and both hindsight endpoints reproduced", flush=True)
