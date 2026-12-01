"""Learn when to spend one daily airflow intervention, using outcomes of waiting on held-out dates."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e289"))
from cost_policy import HistoricalStudy, STARTS, STAGES, WORLDS, evaluate, park, publish, regression
from day_costs import branch_traces, costs, physical_step, recovery_brake

PROJECT = "e290_single_profile"
MODES = ("wait_value", "greedy", "fixed", "clairvoyant")


def options(delta):
    slots, n, actions, metrics = delta.shape
    ordered = delta.transpose(1, 0, 2, 3).reshape(n, slots * actions, metrics)
    return np.concatenate([np.zeros((n, 1, metrics)), ordered], axis=1)


def eligible(values):
    return (values[..., 0] > 0) & (values[..., 1:] <= [0., 0., .05]).all(axis=-1)


def best(values):
    """Index zero is abstention and 1..K index the supplied actions."""
    score = np.where(eligible(values), values[..., 0], -np.inf)
    return np.column_stack([np.zeros(len(values)), score]).argmax(axis=1)


def fit_now(x, y):
    mu, sd = x.mean(axis=1), x.std(axis=1)
    sd[np.ptp(x, axis=1) == 0] = 1.
    z = (x - mu[:, None]) / sd[:, None]
    matrix = np.stack([regression(xi, yi) for xi, yi in zip(z, y)])
    return dict(mu=mu, sd=sd, now=matrix)


def calculate(model, slot, x, name):
    z = (x.astype(float) - model["mu"][slot]) / model["sd"][slot]
    m = model[name][slot]
    return z @ m[:-1] + m[-1]


def immediate(model, slot, x):
    return calculate(model, slot, x, "now").reshape(len(x), 3, 4)


def after_greedy(y, ids):
    """Physical outcomes strictly after each slot under this fixed first-hit rule."""
    carry = np.zeros((y.shape[1], 4))
    after = np.empty((len(y), *carry.shape))
    for t in reversed(range(len(y))):
        after[t] = carry
        used = np.flatnonzero(ids[t])
        carry[used] = y[t, used, ids[t, used]-1]
    return after


def learn(parts):
    x = np.concatenate([p["obs"] for p in parts], axis=1).astype(float)
    y = np.concatenate([p["delta"] for p in parts], axis=1)
    dates = np.concatenate([p["day"] for p in parts])
    assert x.shape == (7,120,11) and y.shape == (7,120,3,4) and len(np.unique(dates)) == 12
    later = np.full((7,len(dates),4), np.nan)
    for day in np.unique(dates):
        test = dates == day
        assert test.sum() == 10
        model = fit_now(x[:,~test], y[:,~test])
        ids = np.stack([best(immediate(model,t,x[t,test])) for t in range(7)])
        later[:,test] = after_greedy(y[:,test],ids)
    assert np.isfinite(later).all() and (later[-1] == 0).all()
    model = fit_now(x,y)
    z = (x - model["mu"][:,None]) / model["sd"][:,None]
    model["wait"] = np.stack([regression(zt,yt) for zt,yt in zip(z,later)])
    assert not model["wait"][-1].any()
    model["fixed"] = best(options(y)[:,1:].mean(axis=0,keepdims=True))[0]
    return model


class Selector:
    def __init__(self, mode, model, n, codes=None):
        assert mode in MODES
        self.mode, self.model, self.codes = mode, model, codes
        self.used = np.zeros(n,dtype=bool)

    def __call__(self, obs, step):
        t = STARTS.index(step)
        if self.mode in ("fixed","clairvoyant"):
            code = self.model["fixed"] if self.mode == "fixed" else self.codes
            ids = np.broadcast_to(np.where((code > 0) & ((code-1)//3 == t), (code-1)%3+1, 0),
                                  (len(obs),)).copy()
        else:
            current = immediate(self.model,t,obs)
            ids = best(current)
            if self.mode == "wait_value":
                future = calculate(self.model,t,obs,"wait")
                waiting = np.where(eligible(future), future[:,0], 0.)
                proposed = np.flatnonzero(ids)
                skip = current[proposed,ids[proposed]-1,0] <= waiting[proposed]
                ids[proposed[skip]] = 0
        ids[self.used] = 0
        self.used |= ids != 0
        return ids


def archived_fit(root, seed, world):
    rel = Path(f"s{seed}")
    with np.load(root/"e287_daily_profile_costs"/rel/f"training_{world}_neutral.npz") as f, \
         np.load(root/"e286_paired_profiles"/rel/f"training_{world}.npz") as original, \
         np.load(root/"e281_flow_memory"/rel/"fit"/world/"baseline.npz") as base:
        for key in ("hidden","day","step","member"):
            np.testing.assert_array_equal(f[key],original[key])
        n = len(base["day"])
        np.testing.assert_array_equal(f["day"], np.tile(base["day"],7))
        np.testing.assert_array_equal(f["member"], np.tile(base["member"],7))
        np.testing.assert_array_equal(f["step"],np.repeat(STARTS,n))
        volume = .25 * base["air"].sum(axis=1)
        np.testing.assert_allclose(f["volume"].reshape(7,n),np.tile(volume,(7,1)),rtol=0,atol=1e-9)
        c = f["day_cost"].reshape(7,n,4,4)
        return dict(obs=original["obs"].reshape(7,n,11), delta=effect(c), volume=volume,
                    day=base["day"], member=base["member"])


def effect(cost):
    result = cost[:,:,1:] - cost[:,:,:1]
    result[...,0] *= -1
    result[...,3] /= 95.
    return result
