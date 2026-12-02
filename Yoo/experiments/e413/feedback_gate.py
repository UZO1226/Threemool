"""Evaluate an action-conditioned FCSRL gate at each remaining quarter hour."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from fcsrl.utils import DiscDist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e408"))
import policy

pi = policy.model.pi
PROJECT = "e413_repeated_feasibility"


@torch.no_grad()
def risk(agent, state, flow, inspect):
    action = agent._t(pi.old.air_to_action(flow)[:, None])
    projected = agent.encoder.zsa(state, action)
    logits = agent.feasi_head(projected)
    dist = DiscDist(logits.unsqueeze(0), agent.bucket_low, agent.bucket_high, agent.n_buckets)
    score = dist.mean().cpu().numpy().reshape(-1).astype(float)
    assert np.isfinite(score).all()
    if inspect:
        values = logits.cpu().numpy().astype(float)
        weights = np.exp(values - values.max(1, keepdims=True))
        center = (weights / weights.sum(1, keepdims=True)) @ np.linspace(agent.bucket_low, agent.bucket_high, agent.n_buckets)
        np.testing.assert_allclose(score, np.sign(center)*np.expm1(abs(center)), rtol=1e-5, atol=1e-6)
    return score


def simulate(study, stage, world, case, method, *, direction=None):
    if direction not in (None, "cut", "raise"):
        raise ValueError(f"Unknown flow direction {direction}")
    start = np.where(case.code, 6*((case.code-1)//3)+12, 120)
    audit = np.full((len(start), 4, 4), np.nan)
    visits = np.zeros((len(start), 4), int)

    def switch(t, obs, log, base, goal, candidate, accepted):
        allowed = (start == t) & (candidate < base)
        rows = np.flatnonzero((start + 2 <= t) & (t < start + 6))
        if not len(rows):
            return allowed
        slot = t - start[rows] - 2
        visits[rows, slot] += 1
        feasible = np.where(accepted[rows], candidate[rows], base[rows])
        if method == "both":
            allowed[rows] = True
            return allowed
        agent = study.agent
        # Pad both arms to the same fixed batch shape, avoiding shape-dependent rounding.
        actual = base.copy()
        actual[rows] = feasible
        state = agent.encoder.zs(agent._t(agent.obs_normalizer(obs)))
        inspect = not np.isfinite(audit).any()
        baseline = risk(agent, state, base, inspect)
        proposal = risk(agent, state, actual, inspect)
        np.testing.assert_array_equal(baseline[actual == base], proposal[actual == base])
        change = proposal[rows] - baseline[rows]
        take = change < 0 if method == "lower" else change > 0
        if direction == "cut":
            take &= feasible < base[rows]
        elif direction == "raise":
            take &= feasible > base[rows]
        allowed[rows] = take
        audit[rows, slot] = np.column_stack((base[rows], feasible, change, take))
        return allowed

    trace, _ = pi.simulate(study, world, study.dates[stage], case.code, "both",
                           initial_pulse=False, recovery_switch=switch)
    np.testing.assert_array_equal(visits, np.repeat((case.code > 0)[:, None], 4, axis=1))
    before = np.arange(120) < start[:, None]+2
    np.testing.assert_array_equal(trace[before], case.paths[0][before])
    if method == "both":
        np.testing.assert_array_equal(trace, case.paths[policy.model.mag.MENU.index("both")])
    else:
        row, k = np.nonzero(visits)
        base, alternate, score, take = audit[row, k].T
        np.testing.assert_array_equal(trace[row, start[row]+2+k, 0], np.where(take.astype(bool), alternate, base))
        assert (abs(alternate-base) <= pi.LIMIT+1e-8).all()
    return trace, audit


def hashes(folder):
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}


def run(root, seed, smoke):
    study = pi.HistoricalStudy(seed, root/PROJECT)
    initial = hashes(study.checkpoint)
    metrics, activity = [], []
    for stage in (("fit",) if smoke else ("fit", "check")):
        for world in (("raw",) if smoke else pi.WORLDS):
            case = policy.load(root, seed, stage, world, "off")
            simulate(study, stage, world, case, "both")
            paths = dict(zip(policy.model.mag.MENU, case.paths))
            for method in ("lower", "higher"):
                path, audit = simulate(study, stage, world, case, method)
                paths[method] = path
                base, alt, score, take = audit[case.code>0].reshape(-1,4).T
                for direction, keep in (("cut", alt < base), ("raise", alt > base), ("unchanged", alt == base)):
                    activity.append(dict(seed=seed, stage=stage, world=world, method=method, direction=direction,
                                         proposed=int(keep.sum()), taken=int(take[keep].sum()), ties=int((score[keep]==0).sum())))
                if not smoke:
                    pi.publish(study.out/f"{stage}_{world}_{method}.npz", day=case.day, member=case.member,
                               code=case.code, trace=path, audit=audit)
            for end in policy.capacity.ENDS:
                ref = policy.capacity.report.physical(case.neutral, end).mean(0)
                for method, path in paths.items():
                    delta = policy.capacity.report.physical(path, end).mean(0) - ref
                    safe = (delta[1:] <= policy.tree.LIMIT+1e-9).all()
                    saving = -100*delta[0]/ref[0]
                    metrics.append(dict(seed=seed, stage=stage, world=world, method=method, end=end, saving_pct=saving,
                                        safe=safe, half=safe and saving>=.5, **dict(zip(policy.capacity.report.MEASURES, delta))))
    assert initial == hashes(study.checkpoint)
    if not smoke:
        pd.DataFrame(activity).to_csv(study.out/"activity.csv", index=False)
        pd.DataFrame(metrics).to_csv(study.out/"metrics.csv", index=False)
    print(seed, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10,15))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        run(args.root, args.seed, args.smoke)
    else:
        for name in ("activity", "metrics"):
            data = pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/(name+".csv")) for s in range(10,15)])
            data.to_csv(HERE/(name+".csv"), index=False)
            if name == "metrics":
                data.groupby(["method","stage","seed"]).half.all().to_csv(HERE/"by_seed.csv")
