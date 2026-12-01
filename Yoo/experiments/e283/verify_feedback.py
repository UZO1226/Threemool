"""Replay both positive-attenuation feedback rules with independent sklearn transitions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from feedback import ARMS, HistoricalStudy, WORLDS, park
from darrow_env import BatchEnv, Dynamics, action_to_air, air_to_action


def predict_members(dynamics, states, inputs, zones, old_zones):
    design = np.column_stack([states, inputs, zones/1000., old_zones/1000.])
    predictions = []
    for member in dynamics.models:
        delta = np.column_stack([model.predict(design) for model in member])
        predictions.append(np.clip(states+delta, 0., dynamics.hi))
    return np.mean(predictions, axis=0)


def permit(history, n, method):
    if not history:
        return np.ones(n, dtype=bool)
    window = np.stack(history if method == "cumulative" else history[-1:])
    return ((window[:, :, 0].sum(0) <= 0) & (window[:, :, 1].sum(0) <= 0)
            & (window[:, :, 2].mean(0) <= .05))


@torch.no_grad()
def check(results, seed, world, stage):
    out = results / "e283_water_feedback"
    study = HistoricalStudy(seed, out)
    source = study.prep/"surrogate.pkl" if world=="raw" else results/"e198/prefix108/surrogate.pkl"
    actual = BatchEnv(study.days, Dynamics(source))
    reference = BatchEnv(study.days, actual.dyn)
    observer = Dynamics(results/"e282_sensor_mapping/raw/corrected.pkl")
    episodes = park.choices.old.all_episodes(study.dates[stage],5)
    n = len(episodes)
    for method in ARMS:
        with np.load(study.out/stage/world/f"{method}.npz") as f:
            archive = dict(f)
        assert list(zip(archive["day"], archive["member"])) == episodes
        observed = actual.reset(episodes)
        reference.reset(episodes)
        ref_obs = reference.obs()
        active_guard, ref_guard = (park.brake(study.forecast) for _ in range(2))
        history = []
        for t in range(actual.T):
            allowed = permit(history, n, method)
            np.testing.assert_array_equal(allowed, archive["allowed"][:,t])
            command = study.agent.act_det(observed).ravel()
            command = np.where(allowed, air_to_action(.9*action_to_air(command)), command)
            command, _ = active_guard(observed, command, actual)
            ref_command, _ = ref_guard(ref_obs, study.agent.act_det(ref_obs).ravel(), reference)
            supplied, ref_air = action_to_air(command), action_to_air(ref_command)
            np.testing.assert_array_equal(ref_air, archive["reference_air"][:,t])
            zones = actual.x["frac"][:,t]*supplied[:,None]
            ref_zones = reference.x["frac"][:,t]*ref_air[:,None]
            states = np.vstack([observed[:,:5],ref_obs[:,:5]]).astype(float)
            estimates = predict_members(observer, states,
                                        np.vstack([actual.x["exo"][:,t],reference.x["exo"][:,t]]),
                                        np.vstack([zones,ref_zones]),
                                        np.vstack([actual.prev_zone,reference.prev_zone]))
            observed, _, _, _, info = actual.step(command)
            predicted_delta = estimates[n:] - estimates[:n]
            reference.state = np.clip(observed[:,:5] + predicted_delta, 0., observer.hi.astype(np.float32))
            reference.prev_air, reference.prev_zone = ref_air, ref_zones
            reference.t += 1
            ref_obs = reference.obs()
            for k, value in (("air",info["air"]), ("nh4",actual.state[:,0]),
                             ("max_do",actual.state[:,2:].max(1)), ("estimated_nh4",ref_obs[:,0]),
                             ("estimated_do",ref_obs[:,2:5].max(1))):
                np.testing.assert_array_equal(value, archive[k][:,t])
            diff_n = (observed[:,0]>4).astype(int) - (ref_obs[:,0]>4)
            diff_d = (observed[:,2:5].max(1)>2).astype(int) - (ref_obs[:,2:5].max(1)>2)
            history.append(np.column_stack([diff_n,diff_d,observed[:,0].astype(float)-ref_obs[:,0]]))
        print(seed,world,stage,method,archive["allowed"].size,"transitions,",
              int((~archive["allowed"]).sum()),"attenuation holds;",
              "independently matched decisions, actual and reference air, measured and estimated NH4 and DO",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("world",choices=WORLDS)
    p.add_argument("stage",choices=("fit","check","early","late"))
    args = p.parse_args()
    check(args.results,args.seed,args.world,args.stage)
