"""Compare single shielded command substitutions with a common closed-loop continuation."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e193"))
import simulate as shield
sys.path.insert(0, str(HERE.parent / "e197"))
from diagnose import interpolate

choices = shield.choices
ARMS = {"base": 0., "down": -.125, "up": .125}


def advance(env, model, action):
    if model == "raw":
        obs, _, _, _, info = env.step(action)
        return obs, info["air"]
    air = shield.action_to_air(action)
    frac = env.x["frac"][:, env.t]
    env.state = interpolate(env.dyn, env.state, env.x["exo"][:, env.t],
                            air, frac, env.prev_zone, env.member)
    env.prev_zone = frac * air[:, None]
    env.prev_air = air
    env.t += 1
    return env.obs(), air


def rollout(env, episodes, policy, dyn, times, model, offset, reference=None):
    guard = shield.brake(dyn)
    assert guard.bias is None and guard.do_bias is None and guard.extra is None
    obs = env.reset(episodes)
    trace = {k: [] for k in ("state", "air", "proposal", "action")}
    for t in range(env.T):
        proposal = policy.act_det(obs)[:, 0].copy()
        hit = times == t
        proposal[hit] = np.clip(proposal[hit] + offset, -1, 1)
        if reference is None:
            action, _ = guard(obs, proposal, env)
        else:
            # This guard has no feedback memory. The calendar, exogenous inputs,
            # member and zone fractions are identical within an episode pair.
            changed = proposal != reference["proposal"][:, t]
            if t:
                changed |= (env.state != reference["state"][:, t-1]).any(axis=1)
                changed |= env.prev_air != reference["air"][:, t-1]
            action = reference["action"][:, t].copy()
            if changed.any():
                action[changed], _ = guard(obs[changed], proposal[changed], shield._Rows(env, changed))

        obs, air = advance(env, model, action)
        trace["air"].append(air.copy())
        trace["state"].append(env.state.copy())
        trace["proposal"].append(proposal)
        trace["action"].append(action.copy())
    return {k: np.stack(v, axis=1) for k, v in trace.items()}


def check_branch(base, alt, times):
    row = np.arange(len(times))
    same = base["air"][row, times] == alt["air"][row, times]
    before = np.arange(base["air"].shape[1])[None, :] < times[:, None]
    for key in ("air", "state"):
        np.testing.assert_array_equal(base[key][before], alt[key][before])
        np.testing.assert_array_equal(base[key][same], alt[key][same])
    np.testing.assert_array_equal(base["proposal"][before], alt["proposal"][before])


def run(out, prefix, seed, model):
    env, _, episodes, policy, _, _ = choices.load(prefix, seed)
    _, prep = choices.folds.paths(choices.ROOT / "e139/main", prefix)
    dyn = choices.trial.fast.Dynamics(prep / "surrogate.pkl")
    for models in dyn.models:
        for j, original in enumerate(models):
            fast = shield.LeafTable(original)
            probe = np.random.default_rng(200).normal(size=(64, original.n_features_in_))
            np.testing.assert_array_equal(original.predict(probe), fast.predict(probe))
            models[j] = fast
    days = sorted({d for d, _ in episodes})
    assert len(days) == 40 and len(set(episodes)) == 200 and env.T == 95
    steps = {d: int(((17 * i % 40) + .5) * env.T / 40) for i, d in enumerate(days)}
    times = np.array([steps[d] for d, _ in episodes])
    row = np.arange(len(episodes))
    records = []
    base = None
    for arm, offset in ARMS.items():
        trace = rollout(env, episodes, policy, dyn, times, model, offset, reference=base)
        nh = trace["state"][:, :, 0]
        do = trace["state"][:, :, 2:].max(axis=2)
        if arm == "base":
            base = trace
            if model == "raw":
                archive = choices.ROOT / f"e193/p{prefix}_s{seed}/shield_selector.npz"
                with np.load(archive) as frozen:
                    np.testing.assert_array_equal(frozen["air"], trace["air"])
                    np.testing.assert_array_equal(frozen["nh"], nh)
                    np.testing.assert_array_equal(frozen["do"], do)
                    np.testing.assert_array_equal(frozen["member"], env.member)
                    np.testing.assert_array_equal(frozen["day"], [d for d, _ in episodes])
        else:
            check_branch(base, trace, times)
        records.append(pd.DataFrame(dict(prefix=prefix, seed=seed, model=model, arm=arm,
            day=[d for d, _ in episodes], member=env.member, t=times,
            proposed=shield.action_to_air(trace["proposal"][row, times]),
            executed=trace["air"][row, times], air=trace["air"].sum(axis=1) * .25,
            nh_minutes=(nh > 4).sum(axis=1) * 15, do_minutes=(do > 2).sum(axis=1) * 15)))
        print(prefix, seed, model, arm, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{prefix}_{seed}_{model}.csv"
    tmp = dest.with_suffix(".tmp")
    pd.concat(records, ignore_index=True).to_csv(tmp, index=False)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("prefix", type=int, choices=(108, 148))
    p.add_argument("seed", type=int, choices=range(10, 15))
    p.add_argument("model", choices=("raw", "interpolated"))
    args = p.parse_args()
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    run(args.out, args.prefix, args.seed, args.model)
