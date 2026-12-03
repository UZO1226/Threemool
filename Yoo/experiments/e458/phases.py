"""Measure the decision value of volume contrasts in three disjoint time intervals."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e456"))
import targets

model, effect, stable = targets.model, targets.effect, targets.stable
planner, direct = targets.planner, targets.direct
PROJECT = "e458_phase_volume_information"
PHASES = ("adjustment", "after_return_day", "after_return_next")
ENDS = (95, 120)
SUBSETS = np.arange(8)[:, None] & (1 << np.arange(3)) != 0


def split_volume(case, rows):
    starts = 14 + 6 * ((case.code[rows] - 1) // 3)
    assert (case.code[rows] > 0).all() and (starts < 95).all()
    phases = np.zeros((len(rows), len(direct.IDS), 2, 3))
    for k, mask in enumerate(direct.IDS):
        paired = .25 * (case.paths[mask, rows, :, 0] - case.paths[0, rows, :, 0])
        time = np.arange(paired.shape[1])[None, :]
        active = (time >= starts[:, None]) & (time < starts[:, None] + 4)
        released = time >= starts[:, None] + 4
        assert not np.any(paired[time < starts[:, None]])
        for j, end in enumerate(ENDS):
            for p, interval in enumerate((active, released & (time < 95), released & (time >= 95))):
                phases[:, k, j, p] = np.where(interval[:, :end], paired[:, :end], 0).sum(axis=1)
            np.testing.assert_allclose(phases[:, k, j].sum(axis=-1), paired[:, :end].sum(axis=-1), atol=1e-8, rtol=0)
    return phases


def training(root, seed, world):
    case = planner.expanded.load(root, seed, world)
    bank = model.build(case)
    rows = np.flatnonzero(case.code)
    np.testing.assert_array_equal(bank.day, case.day[rows].astype("datetime64[D]"))
    parts = split_volume(case, rows)
    flows = case.actions[0, rows, :2]
    immediate = .25 * (flows[:, model.FIRST] - flows[:, :1])
    parts[..., 0] -= immediate[:, :, None]
    air = bank.remainder[..., 0]
    np.testing.assert_allclose(parts.sum(axis=-1), air-air[:, :1], atol=1e-8, rtol=0)
    return bank, parts


def estimate(training_data, keep, query, costs):
    bank, parts = training_data
    d, volume = effect.estimate(bank, keep, query, costs, "anchored")
    pred = np.empty_like(parts[0])
    for bit in (0, 1):
        ids = model.FIRST == bit
        neighbors = model.neighbors_for(bank, keep, query, bit, 10)
        pred[ids] = parts[neighbors].mean(axis=0)[ids]
        pred[ids, :, 0] += costs[bit, :, 0] - costs[0, :, 0]
    np.testing.assert_allclose(pred.sum(axis=-1), d[..., 0]-d[:1, :, 0], atol=1e-8, rtol=0)
    return d, volume, pred


def select(estimates, actual):
    normalized = []
    for (d, volume, pred), truth in zip(estimates, actual):
        candidate = np.broadcast_to(d, (8, *d.shape)).copy()
        correction = np.where(SUBSETS[:, None, None], truth-pred, 0).sum(axis=-1)
        candidate[..., 0] += correction
        np.testing.assert_array_equal(candidate[:, 0], np.broadcast_to(d[0], candidate[:, 0].shape))
        candidate[..., 0] *= 100 / volume
        normalized.append((candidate-stable.LIMIT)/stable.UNIT)
    violation, air = direct.scores(np.concatenate(normalized, axis=2))
    tie = violation == violation.min(axis=1, keepdims=True)
    return direct.IDS[np.where(tie, air, np.inf).argmin(axis=1)]


def physical_rows(seed, stage, world, cell, masks):
    for bits, ids in enumerate(masks):
        delta = cell.delta[np.arange(len(ids)), np.searchsorted(stable.MASKS, ids)].mean(axis=0)
        for j, end in enumerate(stable.CONDITIONS):
            d = delta[j]
            pct = -100*d[0]/cell.air_base[j]
            safe = (d[1:] <= stable.LIMIT[1:]+1e-9).all()
            yield dict(seed=seed, stage=stage, world=world, bits=bits, endpoint=end, saving_pct=pct,
                                safe=safe, half=safe and pct>=.5-1e-9, **dict(zip(direct.MEASURES, d)))


def run(root, seed, smoke):
    banks = [training(root, seed, w) for w in stable.WORLDS]
    folder = f"s{seed}"
    dest = root / PROJECT / folder
    dest.mkdir(exist_ok=True, parents=True)
    water = pd.read_csv(root/model.PROJECT/folder/"water.csv", float_precision="round_trip").set_index(
        ["stage", "world", "day", "member", "bit"]).sort_index()
    metrics, errors = [], []
    for stage in stable.STAGES:
        cases = [planner.prior.load(root, seed, stage, w) for w in stable.WORLDS]
        for key in ("day", "code", "member"):
            np.testing.assert_array_equal(getattr(cases[0], key), getattr(cases[1], key))
        days = cases[0].day.astype("datetime64[D]")
        active = np.flatnonzero(cases[0].code)
        parts = [split_volume(c, active) for c in cases]
        blocked = np.unique(np.r_[days-1, days, days+1])
        eligible = {day: [np.flatnonzero((b.day+1 < day) & ~np.isin(b.day, blocked)) for b,_ in banks]
                    for day in np.unique(days)}
        for wi, (world, case) in enumerate(zip(stable.WORLDS, cases)):
            cell = stable.load(root, seed, stage, world)
            masks = np.zeros((8, len(days)), dtype=int)
            for i, row in enumerate(active):
                keep = eligible[days[row]]
                if not all(len(k) for k in keep):
                    continue
                obs = water.loc[stage, world, case.day[row], case.member[row]]
                x = cell.inputs[row]
                flow = case.actions[0, row, :2]
                np.testing.assert_array_equal(obs.flow.to_numpy(), flow)
                projected = obs[["projected_nh", "projected_do"]].to_numpy()
                query = np.column_stack((np.broadcast_to(x, (2, 6)), obs.step, flow, projected-x[3:5]))
                costs = model.immediate(flow, projected)
                estimates = [estimate(b, k, query, costs) for b, k in zip(banks, keep)]
                realized = [p[i] for p in parts]
                masks[:, row] = select(estimates, realized)
                err = estimates[wi][2][1:] - realized[wi][1:]
                for j, end in enumerate(ENDS):
                    errors.append(dict(seed=seed, stage=stage, world=world, day=case.day[row], member=case.member[row],
                                       end=end, **dict(zip(PHASES, np.abs(err[:, j]).mean(axis=0)))))
            with np.load(root/targets.PROJECT/folder/f"{stage}_{world}.npz") as source:
                for key in ("day", "member"):
                    np.testing.assert_array_equal(source[key], getattr(case, key))
                np.testing.assert_array_equal(masks[[0,7]], source["masks"][0,[0,1]])
            if smoke:
                print(seed, stage, world, "both saved anchors and volume identities verified", flush=True)
                return
            planner.prior.pi.publish(dest/f"{stage}_{world}.npz", day=case.day, member=case.member, masks=masks)
            metrics.extend(physical_rows(seed, stage, world, cell, masks))
    pd.DataFrame(metrics).to_csv(dest/"metrics.csv", index=False)
    pd.DataFrame(errors).to_csv(dest/"errors.csv", index=False)
    print(seed, "complete", flush=True)


def report(root):
    for name in ("metrics", "errors"):
        data = pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
        if name == "metrics":
            data.to_csv(HERE/"metrics.csv", index=False)
            data.query("endpoint in ['day','carry']").groupby(["seed","bits","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
        else:
            data.groupby(["seed","stage","world","end"])[list(PHASES)].mean().to_csv(HERE/"phase_mae.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        run(a.root, a.seed, a.smoke)
