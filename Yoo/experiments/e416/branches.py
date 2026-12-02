"""Enumerate four executable high/low choices at the states their prefixes reach."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e414"))
import deviation

gate, policy, pi = deviation.gate, deviation.policy, deviation.pi
PROJECT = "e416_four_flow_choices"


def simulate_mask(study, world, dates, codes, mask, actions, sensors, following=None):
    active = codes > 0
    start = np.where(active, 6*((codes-1)//3)+12, 120)

    def choose(t, obs, log, base, goal, candidate, accepted):
        use = (t == start) & (candidate < base)
        rows = np.flatnonzero(active & (start+2 <= t) & (t < start+6))
        if not len(rows):
            return use
        slot = t-start[rows]-2
        width = 1 << slot
        node = width-1+(mask & (width-1))
        feasible = np.where(accepted, candidate, base)
        low, high = np.minimum(base,feasible), np.maximum(base,feasible)
        state = study.agent.encoder.zs(study.agent._t(study.agent.obs_normalizer(obs)))
        low_score = gate.risk(study.agent, state, low, False)
        high_score = gate.risk(study.agent, state, high, False)
        measured = np.column_stack((low, high, low_score, high_score, base))[rows]
        known = np.isfinite(actions[node,rows,0])
        np.testing.assert_array_equal(actions[node[known],rows[known]],measured[known])
        np.testing.assert_array_equal(sensors[node[known],rows[known]],obs[rows[known]])
        actions[node,rows] = measured
        sensors[node,rows] = obs[rows]
        use[rows] = np.where((mask & width) != 0, candidate[rows] > base[rows], candidate[rows] < base[rows])
        return use
    return pi.simulate(study,world,dates,codes,"both",
                       initial_pulse=False,recovery_switch=choose,following=following)[0]


def run_cell(root, study, seed, stage, world):
    case = policy.load(root, seed, stage, world, "off")
    reference = case.paths[policy.model.mag.MENU.index("cut")]
    active = case.code > 0
    start = np.where(active, 6*((case.code-1)//3)+12, 120)
    paths = np.empty((16, *reference.shape), dtype=reference.dtype)
    paths[0] = reference
    n = len(active)
    actions = np.full((15, n, 5), np.nan)
    sensors = np.full((15, n, 11), np.nan)
    for slot in range(4):
        f = root/deviation.PROJECT/f"s{seed}"/f"{stage}_{world}_{slot}.npz"
        with np.load(f) as d:
            for key in ("day","member","code"):
                np.testing.assert_array_equal(d[key], getattr(case, key))
            paths[1 << slot] = d["trace"]
            actions[(1 << slot)-1] = d["actions"]
            sensors[(1 << slot)-1] = d["sensors"]

    for mask in range(1,16):
        if mask.bit_count() >= 2:
            paths[mask] = simulate_mask(study, world, study.dates[stage], case.code, mask, actions, sensors)
            print(seed,stage,world,"simulated flow sequence",mask,flush=True)
    assert np.isfinite(actions[:,active]).all() and np.isfinite(sensors[:,active]).all()
    assert np.isnan(actions[:,~active]).all() and np.isnan(sensors[:,~active]).all()
    rows = np.flatnonzero(active)
    for mask in range(16):
        for slot in range(4):
            width = 1 << slot
            prefix = mask & (width-1)
            t = start+2+slot
            before = np.arange(120) < t[:,None]
            np.testing.assert_array_equal(paths[mask][before], paths[prefix][before])
            node = width-1+prefix
            np.testing.assert_array_equal(paths[mask, rows, t[rows],0],actions[node,rows,int(bool(mask & width))])
    return dict(day=case.day,member=case.member,code=case.code,paths=paths,actions=actions,sensors=sensors)


def run(root, seed, smoke):
    study = pi.HistoricalStudy(seed, root/PROJECT)
    for stage in (("fit",) if smoke else ("fit","check")):
        for world in (("raw",) if smoke else pi.WORLDS):
            dest = study.out/f"{stage}_{world}.npz"
            if not dest.exists():
                data = run_cell(root,study,seed,stage,world)
                pi.publish(dest,**data)
            print(seed,stage,world,"verified source branches",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    run(args.root,args.seed,args.smoke)
