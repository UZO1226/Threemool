"""Best physically observed period outcome at matched frequency and profile, including infeasibility."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from run_delay import PROJECT
from run_load import WORLDS, save_complete
from timing_comparison import daily


def bound(effects, volume, movable):
    n = effects.shape[1]
    assert effects.shape == (2, n, 2, 4) and volume.shape == (2, n)
    np.testing.assert_array_equal(effects[:, ~movable, 0], effects[:, ~movable, 1])
    active = np.flatnonzero(movable)
    count = 1 << len(active)
    base = effects[:, :, 0].sum(axis=1)
    diff = (effects[:, active, 1] - effects[:, active, 0]).transpose(1, 0, 2).reshape(len(active), 8)
    best = -np.inf
    witness = None
    feasible_count = 0
    for lo in range(0, count, 4096):
        ids = np.arange(lo,min(count,lo+4096))
        bits = (ids[:, None] >> np.arange(len(active))) & 1
        sums = base + (bits @ diff).reshape(len(ids), 2, 4)
        good = (sums[..., 1:] <= n * np.array([0., 0., .05])).all(axis=(1,2))
        feasible_count += int(good.sum())
        gain = (100 * sums[..., 0] / volume.sum(axis=1)).min(axis=1)
        possible = np.where(good, gain, -np.inf)
        i = possible.argmax()
        if possible[i] > best:
            best = possible[i]
            witness = np.zeros(n, dtype=int)
            witness[active] = bits[i]
    if witness is not None:
        direct = effects[:, np.arange(n), witness]
        assert (direct[..., 1:].mean(axis=1) <= [0., 0., .05]).all()
        np.testing.assert_allclose(best, (100*direct[..., 0].sum(axis=1)/volume.sum(axis=1)).min(), atol=1e-10)
    return witness, best, feasible_count, count


def report(root, stages):
    rows = []
    calendar = []
    for seed in range(10, 15):
        for stage in stages:
            window = slice(-20,None) if stage in ("early","late") else slice(None)
            arrays, bases, pairs = [], [], []
            for world in WORLDS:
                cell = Path(f"s{seed}")/stage/world
                dates, _, base = daily(root/"e281_flow_memory"/cell/"baseline.npz", baseline=True)
                pair = []
                operating = []
                for method in ("immediate", "always_wait"):
                    other, codes, values = daily(root/PROJECT/cell/(method+".npz"))
                    np.testing.assert_array_equal(other,dates)
                    pair.append(codes[window])
                    operating.append((values-base)[window])
                pairs.append(np.stack(pair))
                arrays.append(np.stack(operating, axis=1))
                bases.append(base[window,0])
            np.testing.assert_array_equal(pairs[0],pairs[1])
            now, wait = pairs[0]
            eligible = (now >= 4) & (now <= 18)
            np.testing.assert_array_equal(wait, now + eligible*3)
            effects = np.stack(arrays)
            effects[...,0] *= -1
            witness, score, possible, total = bound(effects,np.stack(bases),eligible)
            metrics = pd.read_csv(root/PROJECT/f"s{seed}"/f"metrics_{stage}.csv")
            for method, group in metrics.groupby("method"):
                assert len(group) == 2 and set(group.world) == set(WORLDS)
                with np.load(root/PROJECT/f"s{seed}"/stage/WORLDS[0]/(method+".npz")) as trace:
                    used = trace["code"][::5][window]
                assert ((used == now) | (used == wait)).all()
                selections = ((used != now) & eligible).astype(int)
                measured = effects[:,np.arange(len(now)),selections]
                actual_pct = 100 * measured[...,0].sum(axis=1) / np.stack(bases).sum(axis=1)
                reported = group.set_index("world").loc[list(WORLDS)]
                np.testing.assert_allclose(actual_pct, reported.saving_pct, atol=1e-8, rtol=0)
                np.testing.assert_allclose(measured[...,1:].mean(axis=1), reported[["nh","do","mean_nh4"]],
                                           atol=1e-9, rtol=0)
                if (measured[...,1:].mean(axis=1) <= [0.,0.,.05]).all():
                    assert possible > 0 and actual_pct.min() <= score + 1e-9
            passed = score >= .5 if stage in ("early","late") else score > 0.
            rows.append(dict(seed=seed,stage=stage,days=len(now),movable=int(eligible.sum()),combinations=total,
                             water_feasible=possible,best_common_pct=score if possible else np.nan,passed=passed))
            for i,day in enumerate(dates[window]):
                code = int((wait if witness[i] else now)[i]) if witness is not None else None
                calendar.append(dict(seed=seed,stage=stage,day=day,immediate=now[i],wait=wait[i],oracle_code=code))
    return pd.DataFrame(rows),pd.DataFrame(calendar)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("stages",nargs="+",choices=("fit","check","early","late"))
    args=p.parse_args()
    prefix = "_".join(args.stages)
    for name,table in zip(("bound","witness"),report(args.root,args.stages),strict=True):
        save_complete(table,args.root/PROJECT/(prefix+"_"+name+".csv"))
        if name=="bound":
            print(table.to_string(index=False),flush=True)
