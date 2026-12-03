"""Adjust the predicted post-release flow difference from measured actor input changes."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e500_feedback", HERE.parent / "e500" / "feedback.py")
fb = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fb
spec.loader.exec_module(fb)
METHODS = ("observed", "total", "water", "context", "split")
PROJECT = "e509_actor_rebound"


def release_volume(case, rows, masks):
    end_window = 18+6*((case.code[rows]-1)//3)
    traces = case.paths[masks[:, None], rows, :, 0].transpose(1, 0, 2)
    t = np.arange(120)
    use = t >= end_window[:, None]
    return np.stack([.25*(traces[:, :, :end]*use[:, None, :end]).sum(2) for end in (95, 120)], axis=-1)


def design(signals, method):
    if method == "total":
        return signals.sum(axis=-1, keepdims=True)
    if method == "water":
        return signals[..., :1]
    if method == "context":
        return signals[..., 1:]
    assert method == "split"
    return signals


class Study(fb.Study):
    methods = METHODS
    project = PROJECT

    def __init__(self, root, seed, live_check):
        self.fits = {}
        self.checked_fits = set()
        self.live_check = live_check
        self.errors = []
        super().__init__(root, seed)

    def feature_method(self, method):
        return "observed"

    def signals(self, dates, t, before, after):
        states = []
        for step, obs in ((t-1, before), (t, after)):
            exo = np.stack([self.study.days[str(day)]["exo"][step] for day in dates])
            clean, _ = self.inlet(dates, step, obs, exo)
            states.append(clean)
        a, b = states
        water = np.column_stack((b[:, :5], a[:, 5:]))
        context = np.column_stack((a[:, :5], b[:, 5:]))
        # Use the same four states per sample for the historical and operational queries.
        stack = np.stack((a, water, context, b), axis=1)
        req = self.study.agent.act_det(stack.reshape(-1, stack.shape[-1]))[:, 0]
        start, w, c, end = fb.pi.old.action_to_air(req).astype(float).reshape(-1, 4).T
        result = .5*np.column_stack(((w-start)+(end-c), (c-start)+(end-w)))
        np.testing.assert_allclose(result.sum(1), end-start, rtol=0, atol=1e-8)
        return result

    def probe_inputs(self, values, dates, step, previous, current):
        return np.column_stack((values, self.signals(dates, step, previous, current)))

    def build(self, case, world):
        super().build(case, world)
        rows = np.flatnonzero(case.code)
        times = 15+6*((case.code[rows]-1)//3)
        for bit in (0, 1):
            bank = self.banks[world, bit]
            bank.response = np.empty((len(rows), 2))
            for t in np.unique(times):
                ix = np.flatnonzero(times == t)
                r = rows[ix]
                bank.response[ix] = self.signals(bank.days[ix], int(t), case.sensors[0, r], case.sensors[1+bit, r])
            masks = fb.IDS[fb.IDS % 2 == bit]
            vol = release_volume(case, rows, masks)
            bank.tail = vol-vol[:, :1]

    def coefficients(self, bank, method, date, stage):
        key = id(bank), method, date, stage
        if key not in self.fits:
            blocked = np.array(self.study.dates[stage], dtype="datetime64[D]")
            excluded = np.r_[blocked-1, blocked, blocked+1]
            keep = (bank.days+1 < date) & ~np.isin(bank.days, excluded)
            d = design(bank.response[keep], method)
            scale = d.std(0)
            scale[scale < 1e-8] = 1.
            z = (d-d.mean(0))/scale
            y = bank.tail[keep].reshape(len(z), -1)
            beta = np.zeros((z.shape[1], y.shape[1]))
            if len(np.unique(bank.days[keep])) > 1:
                beta = np.linalg.solve(z.T@z+5*np.eye(z.shape[1]), z.T@(y-y.mean(0)))
                if method not in self.checked_fits:
                    padded = np.vstack((z, np.sqrt(5)*np.eye(z.shape[1])))
                    target = np.vstack((y-y.mean(0), np.zeros((z.shape[1], y.shape[1]))))
                    other = np.linalg.lstsq(padded, target, rcond=None)[0]
                    np.testing.assert_allclose(beta, other, atol=1e-7, rtol=1e-9)
                    self.checked_fits.add(method)
            self.fits[key] = scale, beta
        return self.fits[key]

    def decide(self, method, date, stage, original, x):
        bit = original%2
        masks = fb.IDS[fb.IDS%2 == bit]
        base, = np.flatnonzero(masks == original)
        pred, scores, counts = [], [], []
        for world in fb.pi.WORLDS:
            bank = self.banks[world, bit]
            near, _ = self.neighbors(bank, "observed", date, stage, x[:-2])
            if not len(near):
                return original, 0, None
            cost = bank.delta[near].mean(0)
            tail = bank.tail[near].mean(0)
            tail = tail-tail[base]
            if method != "observed":
                scale, beta = self.coefficients(bank, method, date, stage)
                delta = (design(x[-2:], method)-design(bank.response[near], method).mean(0))/scale
                adj = (delta@beta).reshape(len(masks), 2)
                adj = adj-adj[base]
                tail += adj
                cost[..., 0] += adj
            np.testing.assert_array_equal(tail[base], 0.)
            cost[..., 0] *= 100/bank.volume[near].mean(0)
            scores.append((cost-fb.prior.effect.stable.LIMIT)/fb.prior.effect.stable.UNIT)
            counts.append(len(near))
            pred.append(tail)
        _, (choice,) = fb.prior.direct.best_index(np.concatenate(scores, axis=1))
        return int(masks[choice]), min(counts), pred

    def choose(self, method, date, stage, original, x):
        pick, count, _ = self.decide(method, date, stage, original, x)
        return pick, count

    def live(self, case, stage, world, plan, method):
        picks = plan.copy()
        times = 15+6*((case.code-1)//3)
        wi = fb.pi.WORLDS.index(world)
        rows = np.flatnonzero(case.code)
        for t in np.unique(times[rows]):
            rr = rows[times[rows] == t]
            dates = case.day[rr].astype("datetime64[D]")
            bits = plan[rr]%2
            past = case.paths[0, rr[:, None], t-1+np.arange(-3, 0)]
            low, high = case.actions[0, rr, :2].T
            flow = np.where(bits, high, low)
            np.testing.assert_array_equal(flow, case.paths[bits, rr, t-1, 0])
            pre = fb.planner.features(past, low, high)
            common = np.column_stack((pre, np.full(len(rr), t-1), flow))
            before, after = case.sensors[0, rr], case.sensors[1+bits, rr]
            np.testing.assert_array_equal(fb.water(after), case.paths[bits, rr, t-1, 1:].astype(np.float32))
            values = np.column_stack((common, fb.water(after).astype(float)-fb.water(before).astype(float)))
            values = self.probe_inputs(values, dates, int(t), before, after)
            for i, r in enumerate(rr):
                parent = int(plan[r])
                pick, count, pred = self.decide(method, dates[i], stage, parent, values[i])
                picks[r] = pick
                self.audit.append(dict(stage=stage, world=world, method=method, day=case.day[r], member=case.member[r],
                                       step=t, original=parent, chosen=pick, neighbors=count,
                                       actor_water=values[i,-2], actor_context=values[i,-1]))
                if pred is not None:
                    masks = fb.IDS[fb.IDS%2 == bits[i]]
                    actual = release_volume(case, np.array([r]), masks)[0]
                    actual -= actual[masks == parent]
                    err = np.abs(actual-pred[wi])[masks != parent].mean(0)
                    self.errors.append(dict(stage=stage, world=world, method=method, day=case.day[r],
                                            member=case.member[r], day_mae=err[0], carry_mae=err[1]))
        trace = case.paths[picks, np.arange(len(picks))]
        if method == "observed":
            src = self.root / fb.PROJECT / self.study.out.name / f"{stage}_{world}_observed.npz"
            with np.load(src) as f:
                np.testing.assert_array_equal(picks, f["mask"])
                np.testing.assert_array_equal(trace, f["trace"])
        if self.live_check:
            old_n = len(self.audit)
            actual_picks, actual_trace = super().live(case, stage, world, plan, method)
            np.testing.assert_array_equal(actual_picks, picks)
            np.testing.assert_array_equal(actual_trace, trace)
            del self.audit[old_n:]
        return picks, trace


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.seed is not None:
        study = Study(a.root, a.seed, a.pilot)
        study.run(a.pilot)
        if not a.pilot:
            pd.DataFrame(study.errors).to_csv(study.study.out / "errors.csv", index=False)
    else:
        for key in ("metrics", "decisions", "errors"):
            table = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{key}.csv").assign(seed=s) for s in range(10, 15)])
            table.to_csv(HERE / f"{key}.csv", index=False)
            if key == "metrics":
                table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
