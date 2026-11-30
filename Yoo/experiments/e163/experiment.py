"""Replay measured alarms and apply the same correction inside the frozen FCSRL loop."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "e162"), str(HERE.parent / "e157")]
import audit
from min_brake_park import MinAirBrake

OUT = Path("/home/jio/fcsrl_src/results/e163/main")


def forecasts(dyn, state, exo, zone, prev):
    x = np.column_stack([state, exo, zone / 1000, prev / 1000])
    return np.stack([np.clip(state[:, 0] + m[0].predict(x), 0, dyn.hi[0]) for m in dyn.models])


def bounds(pred, omitted):
    keep = np.arange(len(pred))[:, None] != omitted
    mean = np.where(keep, pred, 0).sum(axis=0) / keep.sum(axis=0)
    sd = np.sqrt(np.where(keep, (pred - mean)**2, 0).sum(axis=0) / keep.sum(axis=0))
    margin = np.select([sd < b for b, _ in audit.MARGINS], [m for _, m in audit.MARGINS])
    return mean, margin


def adjustment(y, prev_y, mean, margin):
    linear = np.maximum(0, y + (y - prev_y))
    return np.where(y <= 4, (linear - (mean + margin)) / 2, 0)


class TrendBrake(MinAirBrake):
    previous_nh4 = None

    def __call__(self, obs, action, env):
        state = obs[:, :5].astype(float)
        if env.t == 0:
            self.extra = np.zeros(len(obs))
        else:
            ref_zone = env.prev_air[:, None] * env.x["frac"][:, env.t]
            ref = forecasts(self.dyn, state, env.x["exo"][:, env.t], ref_zone, env.prev_zone)
            mu, margin = bounds(ref, env.member)
            self.extra = adjustment(state[:, 0], self.previous_nh4, mu, margin)
        self.previous_nh4 = state[:, 0].copy()
        return super().__call__(obs, action, env)


def recorded(use_check=False):
    frame, asof, dyn = audit.read_inputs(audit.PREP, audit.RAW, use_check)
    state, exo, zone = [frame[c].to_numpy(float) for c in (audit.STATE, audit.EXO, audit.ZONES)]
    i = np.arange(1, len(frame) - 1)
    y = state[i, 0]
    prev_y = state[i-1, 0]
    z = zone[i]
    prev = zone[i-1]
    assert np.all(z.sum(axis=1) > 1)
    ref_zone = (z / z.sum(axis=1, keepdims=True)) * prev.sum(axis=1, keepdims=True)
    rows = []
    for source, inputs in [("native", exo), ("asof", asof)]:
        actual = forecasts(dyn, state[i], inputs[i], z, prev)
        ref = forecasts(dyn, state[i], inputs[i], ref_zone, prev)
        votes = {k: [] for k in ("park", "raw", "half_margin", "trend_brake")}
        for omit in range(5):
            mu, margin = bounds(actual, omit)
            rm, rg = bounds(ref, omit)
            offset = adjustment(y, prev_y, rm, rg)
            upper = mu + margin
            for k, score in [("park", upper), ("raw", mu),
                             ("half_margin", upper - np.where(y <= 4, rg/2, 0)),
                             ("trend_brake", upper + offset)]:
                votes[k].append(score > 4)
        native, raw = audit.gate(dyn, state[i], inputs[i], z, prev)
        np.testing.assert_array_equal(votes["park"], native)
        np.testing.assert_array_equal(votes["raw"], raw)
        decisions = {k: np.sum(v, axis=0) >= 3 for k, v in votes.items()}
        d = pd.DataFrame(dict(source=source, time=frame.index[i], y=y, last_delta=y-prev_y,
                              next_delta=state[i+1, 0]-y, event=state[i+1, 0] > 4,
                              trend=y+(y-prev_y)>4, **decisions))
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def report(full):
    df = full.loc[full.y <= 4].copy()
    metrics, differences, groups = [], [], []
    for name, d in df.groupby("source"):
        days, dates = pd.factorize(d.time.dt.date)
        boot = np.random.default_rng(0).integers(40, size=(10000, 8))
        blocks = ((boot[:, :, None] + np.arange(5)) % 40).reshape(-1, 40)
        assert len(dates) == 40
        for m in ["park", "raw", "half_margin", "trend", "trend_brake"]:
            counts = audit.daily_counts(days, d.event.to_numpy(), d[m].to_numpy(), 40)
            tp, fp, fn, tn = counts.sum(axis=0)
            metrics.append(dict(input=name, method=m, tp=tp, fp=fp, fn=fn, tn=tn,
                                ppv=tp/(tp+fp), recall=tp/(tp+fn), fpr=fp/(fp+tn)))
            if m == "park":
                baseline = counts
            else:
                diff = counts - baseline
                samples = diff[blocks].sum(axis=1)
                for j, metric in enumerate(["tp", "fp"]):
                    delta = diff.sum(axis=0)[j]
                    lo, hi = np.quantile(samples[:, j], [.025, .975])
                    target = d.event if j == 0 else ~d.event
                    gained = (d[m] & ~d.park & target).sum()
                    lost = (~d[m] & d.park & target).sum()
                    assert gained - lost == delta
                    differences.append(dict(input=name, method=m, metric=metric, gained=gained,
                                            lost=lost, delta=delta, low=lo, high=hi))
        for label, mask in [("false_alarm", d.park & ~d.event), ("miss", ~d.park & d.event),
                            ("hit", d.park & d.event), ("correct_normal", ~d.park & ~d.event)]:
            t = d.loc[mask]
            groups.append(dict(input=name, outcome=label, n=len(t), park_raw=t.raw.sum(),
                               positive_slope=(t.last_delta>0).sum(), trend_alarm=t.trend.sum(),
                               trend_brake_alarm=t.trend_brake.sum(), median_nh4=t.y.median(),
                               median_prev_change=t.last_delta.median(),
                               median_actual_change=t.next_delta.median()))
    for name, data in [("alarms", metrics), ("paired", differences), ("errors", groups)]:
        pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False)
    full.to_csv(OUT / "decisions.csv", index=False)


def control(ev):
    sys.path.insert(0, str(HERE.parent))
    from e157 import evaluate
    evaluate.setup()
    ref = evaluate.ref
    days = ref.G["splits"]["val"]
    env = ref.G["env"][ev]
    agent, _ = ref.load_policy("fcsrl", 0)
    brake = TrendBrake(ref.G["dyn"]["v11"], 3.5, 1, "others", **ref.run_e38.BRAKE)
    act = lambda obs: agent.act_det(obs)[:, 0]
    with np.load(evaluate.reference_log(ev, 0, "shield")) as base:
        obs = env.reset(ref.DE.all_episodes(days, 5))
        old = ref.shield()
        for t in range(3):
            a, used = old(obs, act(obs), env)
            obs, _, _, _, info = env.step(a)
            np.testing.assert_array_equal(base["air"][:, t], info["air"])
        _, log = ref.rollout_log(env, days, act, shield=brake)
        for key in ("day", "member"):
            np.testing.assert_array_equal(log[key], base[key])
        np.testing.assert_array_equal(log["air"][:, 0], base["air"][:, 0])
        items = []
        for arm, trace in [("park", base), ("trend_brake", log)]:
            by_day = pd.DataFrame(dict(day=log["day"], air=trace["air"].sum(axis=1)*.25,
                                       nh4_min=trace["v_nh4"].sum(axis=1)*15,
                                       do_min=trace["v_do"].sum(axis=1)*15,
                                       intervention_pct=trace["used"].mean(axis=1)*100))
            daily = by_day.groupby("day", as_index=False).mean().assign(arm=arm, model=ev)
            items.append(daily)
        pd.concat(items).to_csv(OUT / f"control_{ev}.csv", index=False)
        np.savez_compressed(OUT / f"trajectory_{ev}.npz", **log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["check", "alarms", "v11", "past148"])
    task = parser.parse_args().task
    OUT.mkdir(parents=True, exist_ok=True)
    if task == "check":
        recorded(True)
        assert adjustment(np.array([4.1]), np.array([5.]), 3., .3)[0] == 0
        print("Training-only raw score, majority and boundary checks passed.")
    elif task == "alarms":
        report(recorded())
    else:
        control(task)
