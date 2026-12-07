"""Compare one percentage point of zone allocation at matched and feedback-controlled supply."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e698"))
from online import pi

PROJECT = "e702_spatial_comparison"
AIR = pi.old.action_to_air
MODES = ("baseline","matched","live")


def historical_exchanges(path):
    manifest = json.loads((HERE.parent/"e30/data_manifest.json").read_text())
    normalized = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert hashlib.sha256(normalized).hexdigest()==manifest["raw_sha256"]["train_val_test_online_dataset.csv"]
    frame = pd.read_csv(path,sep="\t",parse_dates=["DATETIME"])
    day = frame.DATETIME.dt.strftime("%Y-%m-%d").to_numpy()
    zones = frame[[f"Q_air_{i}" for i in range(1,6)]].to_numpy()
    total = zones.sum(axis=1)
    before,after = zones[:-1],zones[1:]
    dif = (after-before)/np.maximum(total[:-1,None],1e-30)
    adjacent = (frame.DATETIME.diff()==pd.Timedelta(minutes=15)).to_numpy()[1:] & (day[:-1]==day[1:])
    ok = adjacent & np.isin(day[:-1],manifest["splits"]["train"]) & (total[:-1]>0)
    ok &= (before>=0).all(axis=1) & (after>=0).all(axis=1) & (np.abs(dif.sum(axis=1))<=.01)
    ok &= (dif[:,2]<=-.01) & (dif[:,3]>=.01) & (np.abs(dif[:,[0,1,4]])<=.005).all(axis=1)
    assert ok.sum()==201
    water = frame[["NH4","DO_1","DO_2"]].iloc[:-1].to_numpy()
    ok &= np.isfinite(water).all(axis=1)
    return day[:-1][ok],total[:-1][ok],before[ok]/total[:-1][ok,None],water[ok]


def neighbors(history,cutoffs,air,frac,obs):
    dates,volume,shares,water = history
    near = dates[None,:]<cutoffs[:,None]
    near &= abs(air[:,None]-volume)<=.25*volume
    near &= (abs(frac[:,None,:]-shares)<=.05).all(axis=2)
    near &= (abs(obs[:,None,[0,2,3]]-water)<=np.array([1.,.5,.5])).all(axis=2)
    return near.any(axis=1)


@torch.no_grad()
def rollout(study,world,days,history,cutoffs,mode,frozen=None):
    env = study.envs[world]
    env.reset(pi.old.all_episodes(days,5))
    guard = pi.recovery_brake(study.forecast)
    assert guard.bias is None and guard.do_bias is None
    trace,meters,commands,requests = [],[],[],[]
    for t in range(120):
        if t==95:
            env = pi.continue_env(env,study.days)
        obs = env.obs()
        actor = frozen["requests"][:,t] if mode=="matched" else study.agent.act_det(obs)[:,0]
        cmd,_ = guard(obs,actor,env)
        base = AIR(cmd)
        applied = frozen["commands"][:,t] if mode=="matched" else cmd
        total = AIR(applied)
        frac = env.x["frac"][:,t]
        original = frac.copy()
        supported = np.zeros(len(total),bool)
        take = supported.copy()
        if mode!="baseline" and t<95:
            supported = neighbors(history,cutoffs,total,original,obs)
            candidate = supported & (original[:,2]>=.01) & (total>0) & (base==total)
            candidate &= np.isclose(original.sum(axis=1),1,rtol=0,atol=1e-10)
            if candidate.any():
                frac[candidate,2] -= .01
                frac[candidate,3] += .01
                alternative,_ = guard(obs,actor,env)
                take = candidate & (AIR(alternative)==total)
                frac[~take] = original[~take]
        shifted = frac.copy()
        _,_,_,_,info = env.step(applied)
        np.testing.assert_array_equal(info["air"],total)
        np.testing.assert_array_equal(env.prev_zone,total[:,None]*shifted)
        np.testing.assert_array_equal(shifted[:,[0,1,4]],original[:,[0,1,4]])
        np.testing.assert_allclose(shifted[:,2]-original[:,2],-.01*take,rtol=0,atol=1e-14)
        np.testing.assert_allclose(shifted[:,3]-original[:,3],.01*take,rtol=0,atol=1e-14)
        assert np.all(shifted[take]>=0)
        np.testing.assert_allclose(env.prev_zone[take].sum(axis=1),total[take],rtol=0,atol=1e-6)
        frac[:] = original
        trace.append(np.column_stack((total,env.state[:,0],env.state[:,2:].max(axis=1))))
        meters.append(np.column_stack((supported,take,base!=total,env.state[:,2:5])))
        commands.append(applied.copy())
        requests.append(actor.copy())
    return {k:np.stack(v,axis=1) for k,v in (("trace",trace),("meter",meters),("commands",commands),("requests",requests))}


def run(root,raw,seed,stages):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    history = historical_exchanges(raw)
    for stage in stages:
        dates = list(study.dates[stage])
        day = np.repeat(dates,5)
        cutoff = day if stage=="fit" else np.full_like(day,min(dates))
        for world in ("raw","refit"):
            name = f"{stage}_{world}.npz"
            with np.load(root/"e690_earlier_supply_pairs"/f"s{seed}"/name) as old:
                off = old["off"]
                np.testing.assert_array_equal(old["day"],day)
                member = old["member"]
                np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
            baseline = rollout(study,world,dates,history,cutoff,"baseline")
            np.testing.assert_array_equal(baseline["trace"],off)
            output = dict(day=day,member=member,base=off,base_meter=baseline["meter"])
            for mode in ("matched","live"):
                result = rollout(study,world,dates,history,cutoff,mode,baseline)
                values,meter = result["trace"],result["meter"]
                acted = meter[:,:,1].astype(bool)
                before = ~np.maximum.accumulate(acted,axis=1)
                np.testing.assert_array_equal(values[before],off[before])
                assert not acted[:,95:].any()
                if mode=="matched":
                    np.testing.assert_array_equal(values[:,:,0],off[:,:,0])
                    matched_actions = acted.copy()
                else:
                    np.testing.assert_array_equal(acted.any(axis=1),matched_actions.any(axis=1))
                    np.testing.assert_array_equal(acted.argmax(axis=1),matched_actions.argmax(axis=1))
                output[mode],output[mode+"_meter"] = values,meter
                print(seed,stage,world,mode,"accepted",int(acted.sum()),"paths",int(acted.any(axis=1).sum()),flush=True)
            with TemporaryDirectory(dir=study.out) as tmp:
                p = Path(tmp)/name
                np.savez_compressed(p,**output)
                p.replace(study.out/name)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("raw",type=Path,help="Tilburg train_val_test_online_dataset.csv")
    parser.add_argument("--seed",type=int,choices=range(10,15),required=True)
    parser.add_argument("--stage",nargs="+",choices=("fit","check"),default=("fit","check"))
    a=parser.parse_args()
    run(a.root,a.raw,a.seed,a.stage)
