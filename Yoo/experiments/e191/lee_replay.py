"""Restore frozen weights and check a paired Lee replay against episode records."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import zipfile

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[3]
LEE=ROOT/"Lee"
for path in ("code/darrow","experiments/e42","experiments/e38","experiments/e56","experiments/e63"):
    sys.path.insert(0,str(LEE/path))
from quantile_env import FrozenDynamics,FrozenQuantileEnv
from quantile_dynamics import QuantileDynamics,build_arrays,pit
from ppo_config import PPOConfig
from ppo_fcsrl import PPOFCSRLAgent,RepresentationConfig
from trust_policy import TrustPolicy

DATA=Path("/home/jio/fcsrl_src/results/e30/prepared/data.pkl")
FREEZE=json.loads((LEE/"experiments/e42/environment_freeze.json").read_text())


def prepare(root):
    for e in ("e40","e63","e68"):
        files=json.loads((LEE/f"experiments/{e}/artifacts.json").read_text())["files"]
        with zipfile.ZipFile(root/"sources"/(e+".zip")) as z:
            for name,meta in files.items():
                payload=z.read(name)
                assert hashlib.sha256(payload).hexdigest()==meta["sha256"]
                dest=root/"sources"/e/name
                assert dest.resolve().is_relative_to((root/"sources"/e).resolve())
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(payload)
    folder=root/"sources/e40/e40_monotone_quantile"
    summary=json.loads((folder/"summary.json").read_text())
    data=pd.read_pickle(DATA)
    x,delta=build_arrays(data["data"],summary["calibration_days"])
    dyn=QuantileDynamics(folder)
    members=np.repeat(np.arange(5),len(x))
    q=dyn.quantiles(np.tile(x,(5,1)),members)
    bank=pit(q,np.tile(x[:,:5]+delta,(5,1)),np.random.default_rng(3801)).reshape(5,len(x),5)
    bank[...,1]=.5
    out=folder/"pit_bank.npz"
    np.savez_compressed(out,pit=bank)
    sha=hashlib.sha256(out.read_bytes()).hexdigest()
    expected=next(v for k,v in FREEZE["frozen_files_sha256"].items() if k.endswith("pit_bank.npz"))
    print("PIT file",sha,"expected",expected,flush=True)
    return sha==expected


def paths(root,seed):
    s=f"seed_{seed}"
    if seed<5:
        r=root/"sources/e63"
        return (r/"e55_study/policies/new_ppolag_fcsrl"/s,
                r/"e56_study/models/h4"/s,r/"e63_study/comparisons"/s,
                "baseline_native","candidate_matched")
    r=root/"sources/e68/results"
    return (r/"e68_fresh_baselines/captured/new_ppolag_fcsrl"/s,
            r/"e68_fresh_rates/models/h4"/s,r/"e68_fresh_references"/s,
            "original_fcsrl_native","e63_matched")


def run(root,seed):
    folder=root/"sources/e40/e40_monotone_quantile"
    dyn=FrozenDynamics.__new__(FrozenDynamics)
    dyn.model=QuantileDynamics(folder)
    dyn.bank=np.load(folder/"pit_bank.npz")["pit"]
    dyn.hi=dyn.model.hi
    dyn.n_members=5
    dyn.alpha=FREEZE["alpha"]
    data=pd.read_pickle(DATA)
    cases=[(d,m,r) for m in range(5) for r in range(8) for d in data["days"]["val"]]
    def reset():
        env=FrozenQuantileEnv(DATA,dyn,split="val",n_env=len(cases),seed=0)
        env.fixed=[(d,m) for d,m,_ in cases]
        env.fixed_draws=[r for _,_,r in cases]
        return env,env.reset()
    cfg,rates,ref,bname,cname=paths(root,seed)
    settings=json.loads((cfg/"effective_config.json").read_text())
    agent=PPOFCSRLAgent(11,1,config=PPOConfig.from_dict(settings["config"]),
                         repr_config=RepresentationConfig(**settings["representation"]))
    agent.load(cfg/"model_final")
    with (rates/"risk_models.pkl").open("rb") as f:
        chooser=TrustPolicy(agent,pickle.load(f),0)
    offset=json.loads((ref/"summary.json").read_text())["matching"]["offset"]
    env,obs=reset()
    other,alt=reset()
    records=[]
    for t in range(95):
        a=agent.act_det(obs).reshape(-1)
        original=agent.act_det(alt).reshape(-1)
        b=np.clip(chooser.act_det(alt).reshape(-1)+offset,-1,1)
        group=np.where(alt[:,0]>4,0,np.where(alt[:,2:5].max(1)>2,1,2))
        direction=np.where(b-original>1e-6,1,np.where(b-original< -1e-6,-1,0))
        obs,_,_,_,_,x=env.step(a)
        alt,_,_,_,_,y=other.step(b)
        records.append(np.stack([group,direction,x["air"],y["air"],x["v_nh4"],y["v_nh4"],
                                 x["v_do"],y["v_do"]],axis=1))
    arr=np.stack(records)
    checks=[]
    for j,name in enumerate((bname,cname)):
        archived=json.loads((ref/(name+".json")).read_text())["rows"]
        assert [(r["day"],r["member"],r["noise_draw"]) for r in archived]==cases
        targets=pd.DataFrame(archived)
        errors=[np.max(abs(arr[:,:,2+j].sum(0)/4-targets.air_m3)),
                np.max(abs(arr[:,:,4+j].sum(0)-np.rint(targets.nh4_viol_pct*.95))),
                np.max(abs(arr[:,:,6+j].sum(0)-np.rint(targets.do_viol_pct*.95)))]
        checks.append(errors)
    print(seed,"max episode errors (m3, NH4 steps, DO steps)",checks,flush=True)
    valid=all(a<.1 and b==c==0 for a,b,c in checks)
    (root/f"replay_check_{seed}.json").write_text(json.dumps(dict(seed=seed,errors=checks,valid=bool(valid))))
    if valid:
        np.savez_compressed(root/f"lee_{seed}.npz",steps=arr)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=["prepare","replay"])
    p.add_argument("seed",type=int,nargs="?")
    a=p.parse_args()
    os.environ["DARROW_FAST_DYNAMICS"]="1"
    torch.set_num_threads(1)
    if a.stage=="prepare":
        prepare(a.root)
    else:
        run(a.root,a.seed)
