"""Use the frozen FCSRL actor only for a specified class of selector edits."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e144"))
import choices

ARMS = ("selector", "low_cut", "mid_cut", "high_cut", "raise", "actor")


def classify(actor, selected, nh4):
    cut = selected < actor
    return np.select(
        [cut & (nh4 <= 2), cut & (nh4 > 2) & (nh4 <= 4), cut & (nh4 > 4), selected > actor],
        [1, 2, 3, 4], default=0).astype(np.int8)


def run(prefix, seed, out):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env, _, episodes, policy, sel_air, sel_states = choices.load(prefix, seed)
    source = choices.ROOT / f"e139/main/prefix{prefix}/evaluated/seed_{seed}/base_1000.npz"
    with np.load(source) as archived:
        actor_air, actor_states = archived["air"], archived["states"]
    dest = out / f"p{prefix}_s{seed}"
    dest.mkdir()
    for i, arm in enumerate(ARMS):
        obs = env.reset(episodes)
        trace = {name: [] for name in ("air","actor","selected","executed","kind","nh4_before","nh4","max_do")}
        unchanged = np.ones(len(episodes), dtype=bool)
        for t in range(95):
            actor = np.clip(policy.agent.act_det(obs)[:,0], -1, 1)
            selected = policy.act_det(obs)[:,0]
            kind = classify(actor, selected, obs[:,0])
            if arm == "actor":
                executed = actor
            elif arm == "selector":
                executed = selected
            else:
                executed = np.where(kind == i, actor, selected)
            trace["nh4_before"].append(obs[:,0].copy())
            obs, _, _, done, info = env.step(executed)
            unchanged &= (executed == selected)
            np.testing.assert_array_equal(info["air"][unchanged], sel_air[unchanged,t])
            np.testing.assert_array_equal(env.state[unchanged], sel_states[unchanged,t])
            if arm in ("selector","actor"):
                air,states = (sel_air, sel_states) if arm=="selector" else (actor_air, actor_states)
                np.testing.assert_array_equal(info["air"], air[:,t])
                np.testing.assert_array_equal(env.state, states[:,t])
            for name,value in (("actor",actor),("selected",selected),("executed",executed),("kind",kind),
                               ("air",info["air"]),("nh4",env.state[:,0]),("max_do",env.state[:,2:].max(axis=1))):
                trace[name].append(value.copy())
        assert done
        np.savez_compressed(dest / f"{arm}.npz", **{k:np.stack(v,axis=1) for k,v in trace.items()},
                            day=np.array([d for d,_ in episodes]),member=np.array([m for _,m in episodes]))
    print(prefix, seed, "six policies complete", flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("prefix",type=int)
    p.add_argument("seed",type=int)
    a=p.parse_args()
    run(a.prefix,a.seed,a.out)
