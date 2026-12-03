"""Cross historical forecasts with matched terminal simulator costs under frozen prices."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e583 import priced

SOURCES = ("forecast", "air", "water", "exact")


def replace(forecast, truth, source):
    if source == "forecast":
        return forecast
    if source == "exact":
        return truth
    data = forecast.copy()
    columns = slice(0, 1) if source == "air" else slice(1, 4)
    data[..., columns] = truth[..., columns]
    return data


def run(root, seed, pilot):
    history = priced.History(root, seed)
    stored = pd.read_csv(priced.HERE/"decisions.csv").query("seed==@seed")
    weights = pd.read_csv(root/"e583_period_prices"/f"s{seed}"/"weights.csv", float_precision="round_trip")
    weights.set_index(["stage", "day", "parent", "first"], inplace=True)
    outputs, decisions = [], []
    for stage in ("fit", "check"):
        cases = [priced.grouped.load_run(root, seed, stage, w) for w in priced.past.dose.pi.WORLDS]
        for col in (0, 1):
            np.testing.assert_array_equal(cases[0][col], cases[1][col])
        raw_delta = np.stack([priced.past.physical(c[3][:15])-priced.past.physical(c[4]) for c in cases], axis=2)
        for world, case in zip(priced.past.dose.pi.WORLDS, cases):
            day, member, code, _, state, original, _ = priced.past.dose.program(root, f"s{seed}", stage, world)
            np.testing.assert_array_equal(day, case[0])
            paths, neutral = case[3:5]
            prior = stored.query("stage==@stage and world==@world").set_index(["day", "member", "method", "slot"])
            dates = day.astype("datetime64[D]")
            blocked = np.unique(np.r_[dates-1, dates, dates+1])
            for_date = {d: history.mature(d, blocked) for d in np.unique(dates)}
            modes = [(method, src) for method in priced.METHODS for src in SOURCES]
            labels = {key: original.copy() for key in modes}
            for date, donors in for_date.items():
                if not len(donors):
                    continue
                donor_cost = history.normalized(donors)
                volume = np.stack([a.off[donors, :, 0].mean(0) for a in history.archives])
                for r in np.flatnonzero((dates == date) & (state["neighbors"] > 0)):
                    parent = int(state["parent"][r])
                    first = int(state["at45"][r])%2
                    w = weights.loc[(stage, str(date), parent, first), [f"w{i}" for i in range(16)]].to_numpy(float)
                    truth = raw_delta[:, r].copy()
                    truth[..., 0] *= 100/volume
                    truth = (truth-priced.TARGET)/priced.SCALE
                    options = priced.menu(parent, first)
                    initial = {}
                    prefix = dict.fromkeys(modes, first)
                    for slot in (1, 2, 3):
                        t = 15+6*((code[r]-1)//3)+slot-1
                        rankings = {}
                        for pre in set(prefix.values()):
                            current = options[options%(1 << slot) == pre]
                            query = priced.past.features(paths[pre, r:r+1], np.array([t]))[0]
                            forecast, _ = history.predict(donors, donor_cost, query, slot, pre)
                            for key in modes:
                                method, src = key
                                table = replace(forecast, truth, src)
                                rankings[pre, key] = priced.select(table, current, parent, w, method)
                        for key in modes:
                            method, src = key
                            pre = prefix[key]
                            m = rankings[pre, key]
                            old = prior.loc[day[r], member[r], method, slot]
                            if src == "forecast":
                                assert m == old.plan and pre == old.prefix
                            if src == "exact":
                                if slot == 1:
                                    initial[key] = m
                                assert initial[key] == m
                            matched = rankings[int(old.prefix), key]
                            decisions.append(dict(seed=seed, stage=stage, world=world, day=day[r], member=member[r],
                                                  method=method, source=src, slot=slot, prefix=pre, plan=m,
                                                  matched_plan=matched, matched_changed=paths[matched,r,t,0]!=paths[old.plan,r,t,0]))
                        prefix = {k: rankings[pre, k]%(2 << slot) for k, pre in prefix.items()}
                    for key in modes:
                        labels[key][r] = prefix[key]
            for (method, source), masks in labels.items():
                trace = paths[masks, np.arange(len(day))]
                outputs.extend(priced.past.budget.measures(trace, neutral, dict(seed=seed, stage=stage, world=world,
                                                                                method=method, source=source)))
            if pilot:
                return
    dest = root/"e584_cost_components"/f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in (("metrics", outputs), ("decisions", decisions)):
        pd.DataFrame(records).to_csv(dest/f"{name}.csv", index=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        run(a.root, a.seed, a.pilot)
    else:
        for name in ("metrics", "decisions"):
            files = [a.root/"e584_cost_components"/f"s{s}"/f"{name}.csv" for s in range(10, 15)]
            pd.concat([pd.read_csv(f, float_precision="round_trip") for f in files]).to_csv(HERE/f"{name}.csv", index=False)
