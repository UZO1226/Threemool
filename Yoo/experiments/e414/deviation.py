"""Measure one executable flow deviation with the same closed-loop continuation."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e413"))
import feedback_gate as gate

policy, pi = gate.policy, gate.pi
PROJECT = "e414_single_deviation"


def branch(study, stage, world, case, slot):
    reference = case.paths[policy.model.mag.MENU.index("cut")]
    active = case.code > 0
    start = np.where(active, 6*((case.code-1)//3)+12, 120)
    branch_time = start+2+slot
    visit = np.zeros(len(start), int)
    # Columns are reference flow, alternate flow, their respective FCSRL scores, and guarded base flow.
    actions = np.full((len(start), 5), np.nan)
    sensors = np.full((len(start), 11), np.nan)

    def switch(t, obs, log, base, goal, candidate, accepted):
        eligible = (t == start) | ((t >= start+2) & (t < start+6))
        use = eligible & (candidate < base)
        rows = np.flatnonzero(active & (t == branch_time))
        if len(rows):
            alternate = np.where(accepted, candidate, base)
            lower = np.minimum(alternate, base)
            higher = np.maximum(alternate, base)
            state = study.agent.encoder.zs(study.agent._t(study.agent.obs_normalizer(obs)))
            inspect = not visit.any()
            ref_risk = gate.risk(study.agent, state, lower, inspect)
            alt_risk = gate.risk(study.agent, state, higher, inspect)
            np.testing.assert_array_equal(ref_risk[lower == higher], alt_risk[lower == higher])
            actions[rows] = np.column_stack((lower, higher, ref_risk, alt_risk, base))[rows]
            sensors[rows] = obs[rows]
            use[rows] = candidate[rows] > base[rows]
            visit[rows] += 1
        return use

    trace, _ = pi.simulate(study, world, study.dates[stage], case.code, "both",
                           initial_pulse=False, recovery_switch=switch)
    np.testing.assert_array_equal(visit, active.astype(int))
    until_branch = np.arange(120) < branch_time[:, None]
    np.testing.assert_array_equal(trace[until_branch], reference[until_branch])
    rows = np.flatnonzero(active)
    np.testing.assert_array_equal(reference[rows, branch_time[rows], 0], actions[rows, 0])
    np.testing.assert_array_equal(trace[rows, branch_time[rows], 0], actions[rows, 1])
    identical = ~active | (actions[:, 0] == actions[:, 1])
    np.testing.assert_array_equal(trace[identical], reference[identical])
    assert np.isfinite(sensors[active]).all() and np.isfinite(actions[active]).all()
    assert (abs(actions[rows, 1]-actions[rows, 0]) <= pi.LIMIT+1e-8).all()
    return trace, actions, sensors


def run(root, seed, smoke):
    study = pi.HistoricalStudy(seed, root / PROJECT)
    original = gate.hashes(study.checkpoint)
    for stage in (("fit",) if smoke else ("fit", "check")):
        for world in (("raw",) if smoke else pi.WORLDS):
            case = policy.load(root, seed, stage, world, "off")
            for slot in (range(1) if smoke else range(4)):
                dest = study.out / f"{stage}_{world}_{slot}.npz"
                if dest.exists() and not smoke:
                    with np.load(dest) as result:
                        for key in ("day", "member", "code"):
                            np.testing.assert_array_equal(result[key], getattr(case, key))
                    continue
                trace, actions, sensors = branch(study, stage, world, case, slot)
                if not smoke:
                    pi.publish(dest, day=case.day, member=case.member, code=case.code,
                               trace=trace, actions=actions, sensors=sensors)
                print(seed, stage, world, slot, "verified", flush=True)
    assert original == gate.hashes(study.checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=range(10,15))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.root, args.seed, args.smoke)
