"""Identify the decision value of release observations and true post-release air."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e459"))
import terminal

phases, stable, model, direct = terminal.phases, terminal.stable, terminal.model, terminal.direct
planner = phases.planner
PROJECT = "e460_release_information"
MODES = ("zero", "shared_state", "scenario_state", "true_volume")


def endpoints(case, active):
    start = 14+6*((case.code[active]-1)//3)
    last = np.stack([case.paths[m, active, start+3] for m in direct.IDS], axis=1)
    delta = last-last[:,:1]
    return terminal.inputs(delta[..., [1,2,0]], start+4)


def choose(est, actual, state, wi, banks, keep, rule):
    normalized = []
    for j, ((d, volume, pred), bank, rows) in enumerate(zip(est, banks, keep)):
        table = np.broadcast_to(d, (len(MODES), *d.shape)).copy()
        if len(np.unique(bank.day[rows])) >= 2:
            beta = rule.fit(bank, rows)
            shared = np.einsum("mhi,hi->mh", state[wi], beta)
            scenario = np.einsum("mhi,hi->mh", state[j], beta)
            tail = np.stack((np.zeros_like(actual[j]), shared, scenario, actual[j]))
            table[...,0] = d[:1,:,0]+pred[None,...,0]+tail
        else:
            tail = np.broadcast_to(pred[...,1:].sum(axis=-1), table[...,0].shape)
        if j == wi:
            error = np.abs(tail[:,1:] - actual[j][None,1:]).mean(axis=1)
            np.testing.assert_array_equal(error[1], error[2])
        np.testing.assert_array_equal(table[:,0], np.broadcast_to(d[0], table[:,0].shape))
        table[...,0] *= 100/volume
        normalized.append((table-stable.LIMIT)/stable.UNIT)
    violation, air = direct.scores(np.concatenate(normalized, axis=2))
    tie = violation == violation.min(axis=1, keepdims=True)
    return direct.IDS[np.where(tie, air, np.inf).argmin(axis=1)], error


def run(root,seed,smoke):
    banks = [terminal.build(planner.expanded.load(root,seed,w)) for w in stable.WORLDS]
    fitter = terminal.TerminalRule()
    folder = f"s{seed}"
    dest = root/PROJECT/folder
    dest.mkdir(parents=True,exist_ok=True)
    water = pd.read_csv(root/model.PROJECT/folder/"water.csv", float_precision="round_trip").set_index(
        ["stage","world","day","member","bit"]).sort_index()
    metrics, errors = [], []
    for stage in stable.STAGES:
        cases = [planner.prior.load(root,seed,stage,w) for w in stable.WORLDS]
        for key in ("code","day","member"):
            np.testing.assert_array_equal(getattr(cases[0],key), getattr(cases[1],key))
        days = cases[0].day.astype("datetime64[D]")
        active = np.flatnonzero(cases[0].code)
        blocked = np.unique(np.r_[days-1,days,days+1])
        eligible = {day:[np.flatnonzero((b.day+1 < day)&~np.isin(b.day,blocked)) for b in banks] for day in np.unique(days)}
        state = [endpoints(c, active) for c in cases]
        real = [phases.split_volume(c, active)[...,1:].sum(axis=-1) for c in cases]
        for wi,(w,case) in enumerate(zip(stable.WORLDS,cases)):
            cell = stable.load(root,seed,stage,w)
            masks = np.zeros((len(MODES),len(days)), dtype=int)
            mature = np.zeros(len(days),dtype=bool)
            for i,row in enumerate(active):
                keep = eligible[days[row]]
                if not all(len(k) for k in keep):
                    continue
                counts = [len(np.unique(b.day[k])) for b,k in zip(banks,keep)]
                assert counts[0] == counts[1]
                mature[row] = counts[0]>=2
                obs = water.loc[stage,w,case.day[row],case.member[row]]
                x = cell.inputs[row]
                flow = case.actions[0,row,:2]
                np.testing.assert_array_equal(obs.flow.to_numpy(), flow)
                projected = obs[["projected_nh","projected_do"]].to_numpy()
                q = np.column_stack((np.broadcast_to(x,(2,6)),obs.step,flow,projected-x[3:5]))
                cost = model.immediate(flow,projected)
                estimates = [phases.estimate((b,b.parts),k,q,cost) for b,k in zip(banks,keep)]
                masks[:,row], err = choose(estimates,[p[i] for p in real],[s[i] for s in state],wi,banks,keep,fitter)
                if smoke:
                    raw = np.stack([case.paths[m,row,int(obs.step.iloc[0])+3,[1,2,0]] for m in direct.IDS])
                    common,_ = fitter.select(banks,keep,q,cost,"terminal",raw-raw[:1])
                    assert common==masks[1,row]
                for mode, loss in zip(MODES,err):
                    errors.append(dict(seed=seed,stage=stage,world=w,method=mode,mature=mature[row],
                                       day=case.day[row],member=case.member[row],day_mae=loss[0],carry_mae=loss[1]))
            with np.load(root/phases.PROJECT/folder/f"{stage}_{w}.npz") as saved:
                np.testing.assert_array_equal(masks[3,mature], saved["masks"][6,mature])
            if smoke:
                with np.load(root/terminal.PROJECT/folder/f"{stage}_{w}_zero_tail.npz") as saved:
                    np.testing.assert_array_equal(masks[0],saved["mask"])
                print(seed,stage,w,"verified states, zero, and exact tail choices",flush=True)
                return
            planner.prior.pi.publish(dest/f"{stage}_{w}.npz",day=case.day,member=case.member,masks=masks)
            for record in phases.physical_rows(seed,stage,w,cell,masks):
                metrics.append(dict(**record,method=MODES[record["bits"]]))
    pd.DataFrame(metrics).to_csv(dest/"metrics.csv",index=False)
    pd.DataFrame(errors).to_csv(dest/"errors.csv",index=False)
    print(seed,"complete",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    if a.seed is None:
        for name in ("metrics","errors"):
            d = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            if name=="metrics":
                d.to_csv(HERE/"metrics.csv",index=False)
                d.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            else:
                d.groupby(["seed","stage","world","method","mature"])[["day_mae","carry_mae"]].mean().to_csv(HERE/"tail_mae.csv")
    else:
        run(a.root,a.seed,a.smoke)
