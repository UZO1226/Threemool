"""Operate a single learned inspection policy with matched mean, different within-pulse contrasts."""
import argparse
import fcntl
from pathlib import Path
import sys
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "e310"))
from inspection import TriggerResponse, encode, fit, replay
from run_load import (HistoricalStudy, STAGES, WORLDS, evaluate, historical_gate, load_history,
                      park, publish, save_complete, slot_inputs, stage_results, summarize)
from profiles import PROFILES, rates

PROJECT = "e321_pulse_contrast"
TABLES = {
    "half": np.array([[1000,1000], [950,950], [1025,875], [875,1025]]),
    "original": PROFILES,
    "flat": np.array([[1000,1000], [950,950], [950,950], [950,950]]),
}


def verify_mapping():
    for name, table in TABLES.items():
        np.testing.assert_array_equal(table.sum(axis=1), [2000,1900,1900,1900])
        ids = np.arange(4)
        scale = np.stack([rates(ids,t,table) for t in range(95)], axis=1)
        gap = {"original":300, "half":150, "flat":0}[name]
        for step in range(84):
            np.testing.assert_array_equal(scale[:,step], table[:,int(step%12>=6)])
        assert scale[2,0]-scale[2,6] == gap
        np.testing.assert_array_equal(scale[:,84:],1000)


def operate(root, stage, seed):
    if stage in ("early","late") and not historical_gate(root, PROJECT, "half"):
        raise ValueError("historical gate failed")
    study = HistoricalStudy(seed, root/PROJECT)
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dates = np.asarray(study.dates[stage])
        history = load_history(root, seed)
        windows = np.stack([slot_inputs(study.days[d]) for d in history["day"]])
        rules = fit(history, windows, dates, stage)["joint_inspection"]
        params = np.array([encode(r) for r in rules])
        historical = stage in ("fit","check")
        reference = root/"e310_joint_inspection"/f"s{seed}"
        if historical:
            with np.load(reference/f"rules_{stage}.npz") as prior:
                np.testing.assert_array_equal(prior["joint_inspection"],params)
        locked = study.out/f"rules_{stage}.npz"
        if not locked.exists():
            publish(locked, day=dates, params=params)
        with np.load(locked) as saved:
            np.testing.assert_array_equal(saved["params"],params)
            np.testing.assert_array_equal(saved["day"],dates)
        observed = np.stack([slot_inputs(study.days[d]) for d in dates])
        expected = replay(rules, "load", observed)
        episodes = park.choices.old.all_episodes(dates,5)
        rows, effects = [], []
        for world in WORLDS:
            cell = study.out/stage/world
            cell.mkdir(parents=True,exist_ok=True)
            traces = {}
            for name, table in TABLES.items():
                path = cell/(name+".npz")
                if not path.exists():
                    policy = TriggerResponse(rules, "load")
                    traj = evaluate(study,study.envs[world],episodes,name,None,select_profile=policy,profiles=table)
                    publish(path, **traj, code=np.repeat(policy.codes,5),readings=np.stack(policy.received,axis=1))
                with np.load(path) as f:
                    traces[name] = {k:f[k] for k in f.files}
                trace = traces[name]
                np.testing.assert_array_equal(trace["code"],expected)
                np.testing.assert_array_equal(trace["readings"],observed)
                if historical and name=="original":
                    with np.load(reference/stage/world/"joint_inspection.npz") as old:
                        for key in old.files:
                            np.testing.assert_array_equal(trace[key],old[key])
                metrics, _ = stage_results(root,seed,stage,world,{name:PROJECT},profiles=table)
                rows.extend(metrics)
            original = traces["original"]
            asymmetric = (original["profile"] >= 2).any(axis=1)
            for name in ("half","flat"):
                trace = traces[name]
                np.testing.assert_array_equal(trace["profile"],original["profile"])
                for key in ("scale","air","max_do","nh4"):
                    np.testing.assert_array_equal(trace[key][~asymmetric],original[key][~asymmetric])
                for i,day in enumerate(dates):
                    part = slice(5*i,5*i+5)
                    np.testing.assert_array_equal(original["day"][part],day)
                    air_delta = trace["air"][part] - original["air"][part]
                    effects.append(dict(seed=seed,stage=stage,world=world,method=name,day=day,
                                        asymmetric=bool(asymmetric[5*i]),air_changed=bool(np.any(air_delta)),
                                        air_delta=.25*air_delta.sum(axis=1).mean()))
        save_complete(pd.DataFrame(rows),study.out/f"metrics_{stage}.csv")
        save_complete(pd.DataFrame(effects),study.out/f"effects_{stage}.csv")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("action",choices=["operate","historical","all"])
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--stage",choices=STAGES)
    args=p.parse_args()
    verify_mapping()
    if args.action=="operate":
        if args.seed is None or args.stage is None:
            p.error("operate needs seed and stage")
        operate(args.root,args.stage,args.seed)
    else:
        stages=("fit","check") if args.action=="historical" else STAGES
        metrics, result=summarize(args.root,stages,project=PROJECT,methods=tuple(TABLES))
        folder=args.root/PROJECT
        effects=pd.concat([pd.read_csv(folder/f"s{s}"/f"effects_{stage}.csv")
                           for s in range(10,15) for stage in stages],ignore_index=True)
        for name,frame in (("metrics",metrics),("verdict",result),("effects",effects)):
            save_complete(frame,folder/f"{args.action}_{name}.csv")
        print(result.to_string(index=False))
