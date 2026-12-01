"""Compare the predicted cumulative water excess of two shielded actions before execution."""
import argparse
import copy
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXPERIMENTS / "e283"))
from feedback import (AIR_MAX, OBSERVER_SHA, STAGES, WORLDS, HistoricalStudy, WaterBudget,
                      forecast, observer, park, publish, recovery_brake, update_reference, water_cost)
from memory import PairedBrake
from three_step_recovery import accelerate_recovery

METHODS = ("paired", "unconditional")


def projected_excess(balance, steps, predicted, reference):
    limit = np.array([0., 0., .05*(steps+1)])
    return np.maximum(balance + (water_cost(predicted) - water_cost(reference)) - limit, 0.)


def veto_rule(method, current_allow, movable, cut_excess, hold_excess):
    if method == "reactive":
        return np.zeros_like(current_allow)
    can_block = current_allow & movable & (cut_excess > 0.).any(axis=1)
    if method == "unconditional":
        return can_block
    if method != "paired":
        raise ValueError(method)
    return can_block & (hold_excess <= cut_excess).all(axis=1) & (hold_excess < cut_excess).any(axis=1)


def brakes(model):
    factual = PairedBrake(model)
    accelerate_recovery(factual.guard, AIR_MAX)
    return factual, recovery_brake(model)


@torch.no_grad()
def simulate(study, env, episodes, dyn, method, limit=None):
    obs = env.reset(episodes)
    n = len(obs)
    estimated = obs[:,:5].copy()
    ref_air, ref_zone = env.prev_air.copy(), env.prev_zone.copy()
    budget = WaterBudget(n,"cumulative")
    residual = np.zeros((n,5))
    factual_guard, ref_guard = brakes(study.forecast)
    names = ("air", "nh4", "max_do", "estimated_nh4", "estimated_do", "reference_air", "allowed",
             "eligible", "extra_hold", "cut_air", "hold_air", "cut_excess", "hold_excess")
    history = {k: [] for k in names}
    for t in range(env.T if limit is None else limit):
        actor = study.agent.act_det(obs)[:,0]
        reduced = park.choices.old.scale(actor,900)
        cut, hold = factual_guard(obs,env,reduced,actor)
        cut_air, hold_air = park.action_to_air(cut), park.action_to_air(hold)
        ref_obs = obs.copy()
        ref_obs[:,:5], ref_obs[:,-1] = estimated, ref_air/AIR_MAX
        ref_env = copy.copy(env)
        ref_env.prev_zone, ref_env.prev_air, ref_env.state = ref_zone, ref_air, estimated
        ref_command, _ = ref_guard(ref_obs,study.agent.act_det(ref_obs)[:,0],ref_env)
        ref_air = park.action_to_air(ref_command)
        frac, exo = env.x["frac"][:,t], env.x["exo"][:,t]
        ref_next_zone = frac*ref_air[:,None]
        # Predict all three commands using only the information available at t.
        args = (np.vstack([obs[:,:5],obs[:,:5],estimated]), np.tile(exo,(3,1)),
                np.vstack([frac*cut_air[:,None],frac*hold_air[:,None],ref_next_zone]),
                np.vstack([env.prev_zone,env.prev_zone,ref_zone]))
        pred = forecast(dyn,*args).reshape(3,n,5)
        prospective = np.clip(pred + residual, 0., dyn.hi.astype(np.float32)).astype(np.float32)
        cut_excess = projected_excess(budget.balance,t,prospective[0],prospective[2])
        hold_excess = projected_excess(budget.balance,t,prospective[1],prospective[2])
        eligible = budget.allow()
        block = veto_rule(method,eligible,cut_air != hold_air,cut_excess,hold_excess)
        allowed = eligible & ~block
        obs, _, _, _, info = env.step(np.where(allowed,cut,hold))
        factual_pred = np.where(allowed[:,None],pred[0],pred[1])
        residual = obs[:,:5].astype(float) - factual_pred
        estimated = update_reference(obs[:,:5],pred[2],factual_pred,dyn.hi)
        budget.observe(obs[:,:5],estimated)
        ref_zone = ref_next_zone
        values = (info["air"],env.state[:,0],env.state[:,2:].max(1),estimated[:,0],estimated[:,2:].max(1),
                  ref_air,allowed,eligible,block,cut_air,hold_air,cut_excess,hold_excess)
        for key,val in zip(names,values):
            history[key].append(val.copy())
    return dict(day=np.asarray([d for d,_ in episodes]),member=env.member.copy(),
                **{k:np.stack(v,axis=1) for k,v in history.items()})


def toy():
    yes = np.ones(7,dtype=bool)
    eligible, movable = yes.copy(), yes.copy()
    eligible[4], movable[5] = False, False
    cut = np.array([[1,0,0], [1,0,0], [1,0,0], [0,0,0], [1,0,0], [1,0,0], [0,0,.01]])
    hold = np.array([[0,0,0], [0,1,0], [1,0,0], [0,0,0], [0,0,0], [0,0,0], [0,0,.02]])
    np.testing.assert_array_equal(veto_rule("paired",eligible,movable,cut,hold),[1,0,0,0,0,0,0])
    np.testing.assert_array_equal(veto_rule("unconditional",eligible,movable,cut,hold),[1,1,1,0,0,0,1])
    state = np.array([[4.,1.,2.,2.,2.]])
    np.testing.assert_array_equal(projected_excess(np.zeros((1,3)),0,state,state),[[0.,0.,0.]])
    changed = state + np.array([[.25,0.,.5,0.,0.]])
    np.testing.assert_allclose(projected_excess(np.array([[-1.,0.,0.]]),1,changed,state),[[0.,1.,.15]])


def probe(study, dyn):
    from feedback import simulate as reactive
    episodes = park.choices.old.all_episodes(study.dates["fit"][:1],5)
    for world in WORLDS:
        env = study.envs[world]
        test = simulate(study,env,episodes,dyn,"reactive")
        original = reactive(study,env,episodes,dyn,"cumulative")
        for k in original:
            np.testing.assert_array_equal(original[k],test[k])
        assert not test["extra_hold"].any()
        print(world,"475 no-veto transitions reproduce the cumulative controller",flush=True)
    env = study.envs["raw"]
    future = {d:dict(data) for d,data in study.days.items()}
    day = episodes[0][0]
    for k in ("state","exo","frac","air","zone"):
        future[day][k] = future[day][k].copy()
        future[day][k][8:] = 0.
    modified = type(env)(future,env.dyn)
    for method in METHODS:
        normal = simulate(study,env,episodes,dyn,method,limit=8)
        masked = simulate(study,modified,episodes,dyn,method,limit=8)
        for k in normal:
            np.testing.assert_array_equal(normal[k],masked[k])
        print(method,"future replacement preserves all prefix predictions and actions",flush=True)


def run(results, seed, checking, stages):
    toy()
    out = results/"e284_prospective"
    study = HistoricalStudy(seed,out)
    dyn = observer(results)
    if checking:
        probe(study,dyn)
        return
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in stages:
            episodes = park.choices.old.all_episodes(study.dates[stage],5)
            for world in WORLDS:
                dest = study.out/stage/world
                dest.mkdir(parents=True,exist_ok=True)
                for method in METHODS:
                    path = dest/f"{method}.npz"
                    if not path.exists():
                        trace = simulate(study,study.envs[world],episodes,dyn,method)
                        publish(path,**trace,observer_sha=OBSERVER_SHA)
                        print(seed,stage,world,method,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    p.add_argument("--probe",action="store_true")
    a = p.parse_args()
    run(a.results,a.seed,a.probe,a.stages)
