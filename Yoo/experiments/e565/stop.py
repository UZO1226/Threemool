"""Release all remaining corrections after the same initial 45 minutes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e563 import reached

rp = reached.rp
pi = rp.first.pi
PROJECT = "e565_release_remaining"


def rollout(study, stage, world, code, mask, supported, expected=None, mode=None):
    start = np.where(code, 12+6*((code-1)//3), 120)
    stop = np.zeros(len(code), bool)
    def switch(t, obs, log, base, goal, candidate, accepted):
        due = np.flatnonzero(supported & (t == start+3))
        if len(due):
            stop[due] = True
            if expected is not None:
                old = log[t-4][due, 1:].astype(np.float32)
                current = rp.policies.fb.water(obs[due])
                stop[due] = (current[:, 0] < old[:, 0]) & (current[:, 1] > old[:, 1])
        if expected is not None:
            # Previously verified continue paths supply their own commands until release.
            air = expected[:, t, 0]
            return (~stop) & (candidate == air)
        slot = t-start-2
        high = (mask & (1 << np.clip(slot, 0, 3))) != 0
        return ~stop & (((slot == -2) & (candidate < base)) |
               ((slot >= 0) & (slot < 4) & np.where(high, candidate > base, candidate < base)))
    def weight(t):
        return np.where(supported & (t == start+3), np.take([1., .5, 0., 1.], mode), 1.)
    trace, audit = pi.simulate(study, world, study.dates[stage], code, "both",
                               initial_pulse=False, recovery_switch=switch,
                               recovery_weight=weight if expected is not None else None)
    after = stop[:, None] & (np.arange(120) >= start[:, None]+3)
    np.testing.assert_array_equal(trace[:, :, 0][after], audit[:, :, 0][after])
    return trace, stop


def run(root, seed, pilot):
    study = pi.HistoricalStudy(seed, root/rp.first.PROJECT)
    dest = root/PROJECT/f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    folder = f"s{seed}"
    logs = pd.read_csv(root/reached.prices.PROJECT/folder/"decisions.csv").query("method=='guarded'")
    ref = pd.read_csv(root/reached.prices.PROJECT/folder/"metrics.csv").query("method=='guarded'")
    metrics, bounds, events = [], [], []
    for stage in ("fit", "check"):
        cases, arms = [], []
        for world in rp.WORLDS:
            case, menu, _ = rp.available.add_direction(root, study, seed, stage, world)
            days, members, code, _, state, mask, _ = rp.first.dose.program(root, folder, stage, world)
            rows = np.arange(len(days))
            supported = state["neighbors"] > 0
            log = logs.query("stage==@stage and world==@world").set_index(["day", "member"])
            keys = list(zip(days, members))
            assert set(log.index) == {keys[r] for r in rows[supported]}
            selected = menu[log.replan.reindex(keys, fill_value=0).to_numpy(int), rows]
            actual = case[5][selected, rows]
            stop, all_stop = rollout(study, stage, world, code, mask, supported)
            np.testing.assert_array_equal(all_stop, supported)
            start = np.where(code, 12+6*((code-1)//3), 115)
            before = (np.arange(120) < start[:, None]+3) | ~supported[:, None]
            np.testing.assert_array_equal(stop[before], actual[before])
            old = actual[rows, start-1, 1:].astype(np.float32)
            now = actual[rows, start+2, 1:].astype(np.float32)
            gate = supported & (now[:, 0] < old[:, 0]) & (now[:, 1] > old[:, 1])
            weights = np.zeros(len(days))
            for day in np.unique(days):
                available = supported & (days == day)
                if available.any():
                    weights[available] = gate[available].mean()
            if seed == 10 and stage == "fit" and world == "raw":
                mode = log.plan.reindex(keys, fill_value=0).to_numpy(int)//9
                sensor, online_gate = rollout(study, stage, world, code, mask, supported, actual, mode)
                np.testing.assert_array_equal(online_gate, gate)
                np.testing.assert_array_equal(sensor, np.where(gate[:, None, None], stop, actual))
            path = np.stack((actual, stop))
            data = rp.summarize(days, members, code, path, case[6])
            key = dict(seed=seed, stage=stage, world=world)
            for name, p in (("continue", np.zeros(len(days))), ("stop", supported), ("sensor", gate), ("matched", weights)):
                cost = data.delta[0]+p[:, None, None]*(data.delta[1]-data.delta[0])
                record = rp.metrics(data, cost, dict(**key, method=name))
                if name == "continue":
                    reference = ref.query("stage==@stage and world==@world").set_index("end")
                    for v in record:
                        for k in ("air","saving","nh","do","mean_nh"):
                            np.testing.assert_allclose(v[k], reference.loc[v["end"], k], rtol=0, atol=1e-8)
                metrics.extend(record)
            cases.append(list(case))
            cases[-1][5] = path
            costs = data.delta.transpose(1, 0, 2, 3).copy()/len(rows)
            costs[..., 0] *= 100/data.neutral[:, :, 0].mean(0)
            cases[-1][4] = costs
            arms.append(np.broadcast_to(np.arange(2)[:, None], (2, len(rows))))
            changed = np.any(actual != stop, axis=(1, 2))
            assert not (changed & ~supported).any()
            events.extend(dict(**key, day=days[r], member=members[r], supported=supported[r],
                               gate=gate[r], changed=changed[r]) for r in rows)
            pi.publish(dest/f"{stage}_{world}.npz", day=days, member=members, code=code, stop=stop, gate=gate)
            print(seed, stage, world, "prefix and released supply verified", flush=True)
            if pilot:
                return
        for scope, v in zip(("shared", "independent"), reached.components.bound(cases, arms)):
            bounds.append(dict(seed=seed, stage=stage, scope=scope, water=np.isfinite(v),
                               saving=v if np.isfinite(v) else np.nan, half=v >= .5-1e-8))
    for name, table in (("metrics", metrics), ("bounds", bounds), ("events", events)):
        pd.DataFrame(table).to_csv(dest/f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        run(args.root, args.seed, args.pilot)
    else:
        for name in ("metrics", "bounds", "events"):
            results = pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10, 15)])
            results.to_csv(HERE/f"{name}.csv", index=False)
            if name == "metrics":
                passed = results.groupby(["seed","method","stage"]).half.all().unstack()
                passed["joint"] = passed.fit & passed.check
                passed.to_csv(HERE/"by_seed.csv")
