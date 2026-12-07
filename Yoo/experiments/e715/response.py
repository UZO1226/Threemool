"""Measure the marginal value of one further reduction after the first applied pulse."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e711"))
from capture import guard, OUTCOMES

KEYS = ["seed", "world", "day", "member", "end"]
PRE = ["nh4_before", "do_before", "request_before", "base_before", "first_cut"]
POST = ["nh4_change15", "do_change15", "request_change15", "base_change15"]
ROOT_PROJECT = "e715_response_branches"
pi = guard.pi


class Followup:
    def __init__(self, n, policy=None):
        self.n = n
        self.policy = policy
        self.at = np.full(n, -1)
        self.x = np.full((n, len(PRE) + len(POST)), np.nan)
        self.possible = np.zeros(n, bool)
        self.applied = np.zeros(n, bool)
        self.second_cut = np.zeros(n)

    def __call__(self, t, obs, actor, cmd, initial, first, brake, env):
        n = self.n
        assert not first[:n].any()
        new = np.flatnonzero(first[n:])
        air = pi.old.action_to_air
        supply = air(actor)
        if new.size:
            assert (self.at[new] == -1).all()
            self.at[new] = t
            k = new + n
            self.x[new, :5] = np.column_stack((obs[k, 0], obs[k, 2:5].max(1), supply[k],
                                               initial[k], initial[k]-air(cmd[k])))
        chosen = np.flatnonzero((self.at >= 0) & (self.at + 1 == t))
        changed = np.zeros(len(obs), bool)
        if not len(chosen):
            return changed
        k = chosen + n
        now = np.column_stack((obs[k, 0], obs[k, 2:5].max(1), supply[k], initial[k]))
        self.x[chosen, 5:] = now - self.x[chosen, :4]
        proposal = actor.copy()
        proposal[k] = pi.request_for(np.maximum(supply[k]-450, 0), supply[k], actor.dtype)
        safe, _ = brake(obs, proposal, env)
        cut = initial[k] - air(safe[k])
        feasible = (cut > 0) & (cut <= 450)
        chosen, k, cut = chosen[feasible], k[feasible], cut[feasible]
        self.possible[chosen] = True
        active = np.ones(len(k), bool)
        if len(k) and self.policy is not None:
            active = self.policy(self.x[chosen])
        chosen, k = chosen[active], k[active]
        cmd[k] = safe[k]
        self.second_cut[chosen] = cut[active]
        changed[k] = True
        self.applied[chosen] = True
        return changed


def run_part(study, dates, world, bank, saved, smoke, policy=None):
    cb = Followup(5*len(dates), policy)
    episodes, (base, active), (_, meter) = guard.simulate(study, world, dates, bank,
                                                        first_only_log=[], followup=cb)
    first = cb.at >= 0
    np.testing.assert_array_equal(meter[:, :, 1].sum(1), first.astype(int) + cb.applied)
    for i in np.flatnonzero(first):
        assert meter[i, cb.at[i], 1] and bool(meter[i, cb.at[i]+1, 1]) == cb.applied[i]
    b, a = guard.endpoints(base), guard.endpoints(active)
    frame = pd.DataFrame(cb.x, columns=PRE + POST)
    day, member = zip(*episodes)
    frame = frame.assign(seed=study.seed, world=world, day=day, member=member,
                         t=cb.at, possible=cb.possible, applied=cb.applied, second_cut=cb.second_cut)
    data = pd.concat([frame.assign(end=end, baseline_air=b[:, j, 0], **dict(zip(OUTCOMES,(a-b)[:,j].T)))
                      for j, end in enumerate((95,120))], ignore_index=True)
    old = saved[KEYS + OUTCOMES + ["baseline_air","t","available_cut","nh4"]].rename(
        columns={k:"single_"+k for k in OUTCOMES + ["baseline_air","t","available_cut","nh4"]})
    data = data.merge(old, on=KEYS, validate="one_to_one")
    assert len(data) == 2*len(episodes)
    tol = .025 if smoke else 1e-7
    np.testing.assert_allclose(data.baseline_air, data.single_baseline_air, rtol=0, atol=tol)
    np.testing.assert_array_equal(data.t, data.single_t)
    np.testing.assert_allclose(data.first_cut, data.single_available_cut, rtol=0, atol=tol, equal_nan=True)
    np.testing.assert_allclose(data.nh4_before, data.single_nh4, rtol=0, atol=1e-6, equal_nan=True)
    for key in OUTCOMES:
        data["extra_"+key] = data[key] - data["single_"+key]
        np.testing.assert_allclose(data.loc[~data.applied,"extra_"+key], 0, rtol=0, atol=tol)
    return data


def run(root, seed, smoke):
    study = pi.HistoricalStudy(seed, root / ROOT_PROJECT)
    bank, _ = guard.alarms()
    for part, dates in [("early", study.dates["early"]), ("late", study.dates["late"][:-1])]:
        saved = pd.read_csv(root/"e711_paired_state_effect"/f"s{seed}"/f"{part}.csv")
        dates = list(dates[:1] if smoke else dates)
        frames = [run_part(study, dates, w, bank, saved, smoke) for w in ("raw","refit")]
        joined = pd.concat(frames, ignore_index=True)
        if not smoke:
            tmp = study.out / f"{part}.tmp"
            joined.to_csv(tmp,index=False)
            tmp.replace(study.out / f"{part}.csv")
        print(seed, part, len(dates), "verified", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, required=True, choices=range(10,15))
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    run(args.root, args.seed, args.smoke)
