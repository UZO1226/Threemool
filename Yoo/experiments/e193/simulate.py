"""Repay extra air only at low NH4 and test overlap with the frozen Park filter."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e144"))
import choices
sys.path.insert(0,str(HERE.parent/"e174"))
from leaf_table import LeafTable
sys.path.insert(0,str(HERE.parent/"e157"))
from min_brake_park import E15_MARGINS, MinAirBrake, _Rows
from darrow_env import action_to_air, air_to_action

ARMS=("repay","shield_selector","shield_high")


def repay(obs,actor,selected,debt):
    high=(obs[:,0]>4)&(actor>selected)
    flow=action_to_air(selected)
    add=np.where(high,(action_to_air(actor)-flow)*.25,0.)
    pay=np.where(obs[:,0]<=2,np.minimum(debt,.25*flow),0.)
    command=np.where(high,actor,selected)
    command=np.where(pay>0,air_to_action(np.maximum(0.,flow-4*pay)),command)
    return command,debt+add-pay,add,pay


def brake(dyn):
    return MinAirBrake(dyn,3.5,1,"others",trim=True,margins=[(u,m+.1) for u,m in E15_MARGINS],
                       do_limit=1.8,recover=(3,3.5),conflict=.1,plan=(4,1.8,500.))


def run(prefix,seed,out):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    assert (HERE.parent/"e157/min_brake_park.py").read_bytes()==(HERE.parents[2]/"Park/code/min_brake.py").read_bytes()
    env,_,episodes,policy,_,_=choices.load(prefix,seed)
    _,prep=choices.folds.paths(choices.ROOT/"e139/main",prefix)
    dyn=choices.trial.fast.Dynamics(prep/"surrogate.pkl")
    for row in dyn.models:
        for i,model in enumerate(row):
            quick=LeafTable(model)
            x=np.random.default_rng(193).normal(size=(128,model.n_features_in_))
            np.testing.assert_array_equal(quick.predict(x),model.predict(x))
            row[i]=quick
    dest=out/f"p{prefix}_s{seed}"
    dest.mkdir()
    for arm in ARMS:
        obs=env.reset(episodes)
        debt=np.zeros(len(obs))
        guard=brake(dyn)
        shadow=brake(dyn)
        trace={k:[] for k in ("nh_before","actor","selected","input_cmd","air","nh","do","charge","paid","balance","shadow_air")}
        for t in range(95):
            actor=np.clip(policy.agent.act_det(obs)[:,0],-1,1)
            selected=policy.act_det(obs)[:,0]
            high=(obs[:,0]>4)&(actor>selected)
            shadow_air=np.full(len(obs),np.nan)
            add=np.zeros(len(obs))
            pay=np.zeros(len(obs))
            if arm=="repay":
                pre,debt,add,pay=repay(obs,actor,selected,debt)
                action=pre
            else:
                pre=np.where(high,actor,selected) if arm=="shield_high" else selected
                action,_=guard(obs,pre,env)
                if arm=="shield_high" and high.any():
                    same_state,_=shadow(obs[high],selected[high],_Rows(env,high))
                    shadow_air[high]=action_to_air(same_state)
                if seed==10 and t==0 and arm=="shield_selector":
                    rows=np.arange(3)
                    slow=brake(choices.trial.fast.Dynamics(prep/"surrogate.pkl"))
                    expected,_=slow(obs[rows],pre[rows],_Rows(env,rows))
                    np.testing.assert_array_equal(action[rows],expected)
            before=obs[:,0].copy()
            obs,_,_,done,info=env.step(action)
            for k,v in zip(trace,(before,actor,selected,pre,info["air"],env.state[:,0],
                                  env.state[:,2:].max(1),add,pay,debt,shadow_air)):
                trace[k].append(v.copy())
        assert done
        np.savez_compressed(dest/(arm+".npz"),**{k:np.stack(v,axis=1) for k,v in trace.items()},
                day=np.array([d for d,_ in episodes]),member=np.array([m for _,m in episodes]))
        print(prefix,seed,arm,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("prefix",type=int)
    p.add_argument("seed",type=int)
    a=p.parse_args()
    run(a.prefix,a.seed,a.out)
