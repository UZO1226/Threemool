"""Recover boundary observations from archived physical airflow for a possible terminal value readout."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from inflow_update import HistoricalStudy, PARENT, WORLDS, park
from profiles import STARTS, physical_step, recovery_brake
from run_stopping import archived_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e266"))
from quality_response import rollout


def recover(run, env, episodes):
    opening = env.reset(episodes)
    np.testing.assert_array_equal(run["member"], env.member)
    np.testing.assert_array_equal(run["day"], [d for d, _ in episodes])
    air = run["air"]
    exo = env.x["exo"]
    zone = air[..., None] * env.x["frac"][:, :-1]
    water = rollout(env.dyn, env.state, exo[:, :-1], zone, env.prev_zone, env.member)
    np.testing.assert_array_equal(water[..., 0], run["nh4"])
    np.testing.assert_array_equal(water[..., 2:].max(axis=2), run["max_do"])
    # Observation at t contains the water produced by t-1 and the newly arrived exogenous data at t.
    obs = {0: opening}
    for t in range(12, 85, 12):
        x = exo[:, t]
        obs[t] = np.column_stack([water[:, t-1], x[:,0]/1000, x[:,1]/10, x[:,2], x[:,3],
                                  x[:,4]/50, air[:,t-1]/9000]).astype(np.float32)
    return obs


@torch.no_grad()
def verify(root, seed):
    study = HistoricalStudy(seed, root/PARENT)
    episodes = park.choices.old.all_episodes(study.dates["fit"], 5)
    for w in WORLDS:
        env = study.envs[w]
        parent = root / "e281_flow_memory" / f"s{seed}" / "fit" / w / "baseline.npz"
        with np.load(parent) as baseline:
            neutral = recover(baseline, env, episodes)
        archive = archived_fit(root, seed, w)
        for i,t in enumerate(STARTS):
            np.testing.assert_array_equal(archive["obs"][i], neutral[t])
        with np.load(study.out / "fit" / w / "current_start.npz") as run:
            selected = recover(run, env, episodes)
            np.testing.assert_array_equal(run["initial"], selected[0])
            codes = run["code"]
            for t,obs in selected.items():
                not_yet = (codes == 0) | (((codes-1)//3)*12 >= t)
                np.testing.assert_array_equal(obs[not_yet],neutral[t][not_yet])
            if seed == 10:
                env.reset(episodes)
                guard = recovery_brake(study.forecast)
                scales = run["scale"]
                saved = np.stack([run[k] for k in ("air","nh4","max_do")], axis=2)
                for t in range(env.T):
                    if t in selected:
                        np.testing.assert_array_equal(env.obs(),selected[t])
                    trace = physical_step(study, env, guard, scales[:,t])
                    np.testing.assert_array_equal(trace, saved[:,t])
                np.testing.assert_array_equal(env.state[:,0], run["nh4"][:,-1])
            indices = np.flatnonzero(codes)
            if len(indices):
                terminal = np.stack([selected[12*(1+(codes[i]-1)//3)][i] for i in indices])
                normal = study.agent._t(study.agent.obs_normalizer(terminal))
                features = study.agent.policy_input(normal)
                value, _ = study.agent.values(normal)
                assert features.shape == (len(indices),75) and torch.isfinite(value).all()
                np.testing.assert_allclose(value.cpu().numpy(),
                    study.agent.vr(features).flatten().cpu().numpy()*study.agent.config.value_scale, rtol=0,atol=0)
        print(seed, w, len(episodes), "paired 95-step traces and boundary inputs checked", flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10,15))
    args=parser.parse_args()
    for seed in [args.seed] if args.seed else range(10,15):
        verify(args.root, seed)
