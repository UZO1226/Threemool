"""Estimate post-release air use from a short guarded prediction of terminal sensors."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
for folder in ("e458", "e452"):
    sys.path.insert(0, str(HERE.parent / folder))
import phases
import shrink

model, direct, stable = phases.model, phases.direct, phases.stable
pi = phases.planner.prior.pi
PROJECT = "e459_guarded_terminal_air"
ENDS = np.array(phases.ENDS)


def inputs(state_delta, end_step):
    remaining = np.maximum(ENDS - np.asarray(end_step)[..., None], 0) / ENDS
    return state_delta[..., None, :] * remaining[..., None, :, None]


@dataclass
class Bank(model.Bank):
    parts: np.ndarray
    terminal_x: np.ndarray
    tail_air: np.ndarray


def build(case):
    bank = model.build(case)
    rows = np.flatnonzero(case.code)
    start = 14 + 6*((case.code[rows]-1)//3)
    # Raw traces record the water after executing each step and the flow during it.
    terminal = np.stack([case.paths[m, rows, start+3][:, [1,2,0]] for m in direct.IDS], axis=1)
    x = inputs(terminal-terminal[:, :1], start+4)
    parts = phases.split_volume(case, rows)
    tail = parts[..., 1:].sum(axis=-1)
    flow = case.actions[0, rows, :2]
    parts[..., 0] -= .25*(flow[:, model.FIRST]-flow[:, :1])[:, :, None]
    np.testing.assert_allclose(parts.sum(axis=-1), bank.remainder[...,0]-bank.remainder[:,:1,:,0], atol=1e-8, rtol=0)
    return Bank(bank.day, bank.features, bank.remainder, bank.air_base, parts, x, tail)


@torch.no_grad()
def project(study, dyn, obs, exo, frac, prev_zone, initial, first_water, *, cost_steps=None, fraction_path=None):
    n, masks, guards = len(obs), len(direct.IDS), dyn.n_members
    assert guards == 5
    copies = masks * guards
    mask = np.tile(np.repeat(direct.IDS, guards), n)
    guard_id = np.tile(np.arange(guards), n*masks)
    state = np.repeat(obs, copies, axis=0)
    covariates = np.repeat(exo, copies, axis=0)
    angle = np.arctan2(covariates[:,2], covariates[:,3])
    fraction = np.repeat(frac, copies, axis=0)
    if fraction_path is not None:
        assert fraction_path.shape == (n, cost_steps, frac.shape[1])
        np.testing.assert_array_equal(frac, fraction_path[:,0])
    last_zone = np.repeat(prev_zone, copies, axis=0)
    context = SimpleNamespace(t=0, member=guard_id, x={"exo":covariates[:,None], "frac":fraction[:,None]})
    guard = pi.recovery_brake(study.forecast)
    flow = np.repeat(initial[:,model.FIRST], guards, axis=1).ravel()
    np.testing.assert_array_equal(flow.reshape(n,masks,guards), np.broadcast_to(initial[:,model.FIRST,None], (n,masks,guards)))
    costs = []
    for slot in range(4 if cost_steps is None else cost_steps):
        nh = state[:,0].astype(float)
        if slot:
            if fraction_path is not None:
                fraction[:] = np.repeat(fraction_path[:,slot], copies, axis=0)
            clock = angle + 2*np.pi*slot/96
            covariates[:,2] = np.sin(clock)
            covariates[:,3] = np.cos(clock)
            state[:,7:9] = covariates[:,2:4]
            context.state = state[:,:5].astype(float)
            context.prev_zone, context.prev_air = last_zone, flow
            actor = study.agent.act_det(state)[:,0]
            command,_ = guard(state, actor, context)
            base = pi.old.action_to_air(command)
            if slot >= 4:
                flow = base
            else:
                wanted = pi.limits(base, pi.pi_target(flow, nh, last_nh), "both")
                proposed = actor.copy()
                moving = wanted != base
                proposed[moving] = pi.request_for(wanted[moving], base[moving], actor.dtype)
                alternate,_ = guard(state, proposed, context)
                alternative = pi.old.action_to_air(alternate)
                feasible = np.where(moving & pi.inside(alternative-base, wanted-base), alternative, base)
                flow = np.where(mask & (1 << slot), np.maximum(base, feasible), np.minimum(base, feasible))
        zones = fraction * flow[:,None]
        water = model.quality.forecast(dyn, state[:,:5], covariates, zones, last_zone)
        if slot == 0:
            check = np.column_stack((water[:,0],water[:,2:].max(axis=1))).reshape(n,masks,guards,2)
            np.testing.assert_allclose(check, np.broadcast_to(first_water[:,model.FIRST,None], check.shape), atol=1e-8, rtol=0)
        if cost_steps is not None:
            oxygen = water[:,2:].max(axis=1)
            point = np.column_stack((.25*flow, 15.*(water[:,0]>4), 15.*(oxygen>2), water[:,0]))
            costs.append(point.reshape(n,masks,guards,4).mean(axis=2))
        state[:,:5] = water
        state[:,-1] = flow/pi.AIR_MAX
        last_zone, last_nh = zones, nh
    if cost_steps is not None:
        return np.stack(costs,axis=2)
    terminal = np.column_stack((water[:,0],water[:,2:].max(axis=1),flow)).reshape(n,masks,guards,3)
    contrast = (terminal-terminal[:, :1]).mean(axis=2)
    np.testing.assert_array_equal(contrast[:,0], np.zeros((n,3)))
    return contrast


class TerminalRule:
    def __init__(self):
        self.coefficients = {}

    def fit(self, bank, keep):
        key = id(bank), keep.tobytes()
        if key not in self.coefficients:
            _, counts = np.unique(bank.day[keep], return_counts=True)
            assert (counts == 5).all()
            x = bank.terminal_x[keep,1:].reshape(-1,2,3)
            y = bank.tail_air[keep,1:].reshape(-1,2)
            scale = np.sqrt(np.mean(x**2, axis=0))
            scale[scale < 1e-10] = 1
            z = x/scale
            gram = np.einsum("nhi,nhj->hij", z,z)/len(z) + .01*np.eye(3)
            cross = np.einsum("nhi,nh->hi", z,y)/len(z)
            beta = np.linalg.solve(gram, cross[...,None])[...,0]
            np.testing.assert_allclose(np.einsum("hij,hj->hi", gram,beta), cross, atol=1e-7, rtol=0)
            self.coefficients[key] = beta/scale
        return self.coefficients[key]

    def select(self, banks, eligible, query, costs, method, release=None):
        if not all(len(k) for k in eligible):
            return 0, None
        forecasts, scores = [], []
        for bank, keep in zip(banks, eligible):
            d, volume, pred = phases.estimate((bank, bank.parts), keep, query, costs)
            if len(np.unique(bank.day[keep])) >= 2:
                anchor = d[0,:,0].copy()
                assert np.all(query[:,6] == query[0,6])
                if method == "terminal":
                    x = inputs(release, int(query[0,6])+4)
                    tail = np.einsum("mhi,hi->mh", x, self.fit(bank,keep))
                else:
                    assert method == "zero_tail"
                    tail = 0.
                d[...,0] = anchor+pred[...,0]+tail
                np.testing.assert_array_equal(d[0,:,0], anchor)
            forecasts.append(d)
            scaled = d.copy()
            scaled[...,0] *= 100/volume
            scores.append((scaled-stable.LIMIT)/stable.UNIT)
        _,(i,) = direct.best_index(np.concatenate(scores,axis=1))
        return int(direct.IDS[i]), forecasts


def live(study, case, stage, world, dyn, banks, method, selector):
    return model.live(study, case, stage, world, dyn, banks, method, selector=selector,
                      release_projection=project if method=="terminal" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10,15))
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    if a.seed is not None:
        shrink.run(a.root,a.seed,a.smoke,build=build,selector=TerminalRule().select,project_name=PROJECT,
                   methods=("zero_tail","terminal"),audit_baseline=True,live=live)
    else:
        for name in ("metrics","cost_error"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            if name=="metrics":
                d.to_csv(HERE/"metrics.csv",index=False)
                d.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            else:
                d.groupby(["seed","stage","world","method","end"])[[*direct.MEASURES,"air_contrast_mae"]].mean().to_csv(HERE/"cost_mae.csv")
