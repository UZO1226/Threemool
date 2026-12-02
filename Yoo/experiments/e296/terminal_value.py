"""Fit paired finite-day volume values and compare their precommitted air estimates."""
import fcntl
from pathlib import Path

import numpy as np
import torch

from branches import PROJECT, HistoricalStudy, WORLDS, library, publish
from profile_results import save_complete
from value_errors import date_errors, evaluate_omitted, summarize

LEARNED = {"paired_fcsrl":75, "paired_sensor":11}
METHODS = (*LEARNED, "frozen_reward", "during_only", "current_start")


@torch.no_grad()
def differences(agent, observations):
    """All four profiles share a row position in their respective model calls."""
    n = len(observations)
    assert observations.shape == (n,7,4,11)
    # Paths in a pair have the same exogenous observations at the same end time.
    np.testing.assert_array_equal(observations[:,:,1:,5:10]-observations[:,:,:1,5:10],0.)
    features, rewards = [], []
    for j in range(4):
        states = observations[:,:,j].reshape(-1,11)
        norm = agent._t(agent.obs_normalizer(states))
        phi = agent.policy_input(norm)
        reward = agent.vr(phi).flatten() * agent.config.value_scale
        np.testing.assert_array_equal(norm.cpu().numpy(),phi[:,:11].cpu().numpy())
        features.append(phi.cpu().numpy().reshape(n,7,75).astype(float))
        rewards.append(reward.cpu().numpy().reshape(n,7).astype(float))
    x = features[0][:,:,None] - np.stack(features[1:],axis=2)
    frozen = 2250*(np.stack(rewards[1:],axis=2)-rewards[0][:,:,None])
    assert np.isfinite(x).all() and np.isfinite(frozen).all()
    return x,frozen


def fit_linear(x,y):
    """Independent RMS-normalized ridge per end time, without an intercept."""
    scales, coefficients = [], []
    for i in range(7):
        design = x[:,i].reshape(-1,x.shape[-1])
        target = y[:,i].reshape(-1)
        scale = np.sqrt(np.mean(design**2,axis=0))
        scale[scale==0] = 1.
        z = design / scale
        n,d = z.shape
        system = z.T @ z / n + .01*np.eye(d)
        beta = np.linalg.solve(system,z.T @ target / n)
        np.testing.assert_allclose(z.T @ (z @ beta - target)/n + .01*beta,0.,rtol=0,atol=1e-8)
        scales.append(scale)
        coefficients.append(beta)
    return np.stack(coefficients)/np.stack(scales)


def load_training(study, world, days):
    features, targets = [], []
    for day in days:
        with np.load(study.out/"history"/world/f"{day}.npz") as f:
            assert f["day"].item() == day and day in f["batch"]
            np.testing.assert_array_equal(f["member"],np.arange(5))
            features.append(differences(study.agent, f["terminal"])[0])
            targets.append(f["tail"])
    return np.stack(features),np.stack(targets)


def score_fixed(study,world):
    rows = []
    for day in study.dates["fit"]:
        with np.load(study.out/"history"/world/f"{day}.npz") as history:
            assert history["day"].item() == day
            np.testing.assert_array_equal(history["member"],np.arange(5))
            _,frozen = differences(study.agent,history["terminal"])
            actual = history["tail"].reshape(5,21)
            # Verify the physical outcome independently of the value estimates.
            archive = study.out.parent.parent/"e292_calendar_coverage"/f"s{study.seed}"/"training"/world
            with np.load(archive/f"{day}.npz") as full:
                np.testing.assert_allclose(actual+history["during"].reshape(5,21),
                                           full["outcomes"][:,1:,0],atol=1e-9,rtol=0)
            for name,change in (("frozen_reward",frozen.reshape(5,21)),("during_only",np.zeros_like(actual))):
                rows.extend(date_errors(study,world,day,name,change,actual))
    _,summary = summarize(rows,2)
    save_complete(summary,study.out/f"fixed_error_{world}.csv")
    return summary


def fit_models(study, world, days):
    x,y = load_training(study,world,days)
    assert len(days)==len(set(days))==84
    folder = study.out/"models"/world
    folder.mkdir(parents=True,exist_ok=True)
    for omit in [*study.dates["fit"],"external"]:
        include = days != omit
        assert include.sum() == (84 if omit == "external" else 83)
        train_x = x[include].reshape(-1,7,3,75)
        train_y = y[include].reshape(-1,7,3)
        coefficients = {name:fit_linear(train_x[...,:d],train_y) for name,d in LEARNED.items()}
        publish(folder/f"{omit}.npz",days=days[include],**coefficients)
    return evaluate_omitted(study,world,days,x,y,forecasts,LEARNED)


def forecasts(agent, observations, during, models):
    x,frozen = differences(agent,observations)
    assert during.shape == x.shape[:-1]
    result = {"frozen_reward":during + frozen, "during_only":during}
    for name,d in LEARNED.items():
        tail = np.einsum("nsad,sd->nsa",x[...,:d],models[name])
        result[name] = during + tail
    # Column zero is the physical neutral reference and has exactly zero effect.
    return {name:np.column_stack([np.zeros(len(arr)),arr.reshape(-1,21)]) for name,arr in result.items()}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--fixed-only",action="store_true",help="Score the two pre-existing controls on observed terminal states")
    p.add_argument("--worlds",nargs="+",choices=WORLDS,default=WORLDS)
    a = p.parse_args()
    study = HistoricalStudy(a.seed,a.root/PROJECT)
    model,_ = library(a.root,study)
    for world in a.worlds:
        if a.fixed_only:
            print(score_fixed(study,world).to_string(index=False),flush=True)
            continue
        with (study.out/f".fit_{world}.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            summary = fit_models(study,world,model["day"])
        print(summary.to_string(index=False),flush=True)
        print(a.seed,world,"13 date-specific training sets verified",flush=True)
