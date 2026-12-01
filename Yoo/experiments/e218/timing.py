"""Replay the marginal-floor shield budgets using prespecified time profiles."""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay import choices, park


def match_shape(record, budget, lower):
    """Find a multiplier per episode with the exact mean target after clipping."""
    assert (record>0).all() and (budget>=lower-1e-7).all() and (budget<=9000+1e-7).all()
    lo = np.zeros_like(budget)
    hi = 9000/record.min(axis=1)
    for _ in range(60):
        mid = (lo+hi)*.5
        mean = np.clip(record*mid[:,None],lower,9000).mean(1)
        lo,hi = np.where(mean<budget,mid,lo),np.where(mean<budget,hi,mid)
    flow = np.clip(record*((lo+hi)*.5)[:,None],lower,9000)
    np.testing.assert_allclose(flow.mean(1), budget, atol=1e-7,rtol=0)
    return flow


def run(root, world):
    _, prep = choices.folds.paths(root/"e139/main",108)
    split, days = choices.folds.load_days(prep/"data.pkl")
    floor = np.quantile(np.concatenate([days[d]["air"] for d in split["train"]]),.01)
    dates = split["val"]
    episodes = choices.old.all_episodes(dates,5)
    record = np.stack([days[d]["air"][:-1] for d,_ in episodes])
    path = prep if world=="raw" else root/"e198/prefix108"
    dyn = choices.trial.fast.FastDynamics(path/"surrogate.pkl")
    env = choices.trial.fast.BatchEnv({d:days[d] for d in dates},dyn)
    folder = root/f"e218/timing/{world}"
    folder.mkdir(parents=True,exist_ok=True)
    for seed in range(10,15):
        with np.load(root/f"e217/early/{world}/s{seed}/shield.npz") as z:
            np.testing.assert_array_equal(z["day"],[d for d,_ in episodes])
            np.testing.assert_array_equal(z["member"],[m for _,m in episodes])
            budget=z["air"].mean(1)
        profiles=dict(constant=np.broadcast_to(budget[:,None],record.shape),
                      scaled=match_shape(record,budget,0.),scaled_floor=match_shape(record,budget,floor))
        if seed==10: profiles["lower_only"]=np.full_like(record,floor)
        air=np.concatenate(list(profiles.values()))
        env.reset(episodes*len(profiles))
        nh,do=[],[]
        for t in range(95):
            _,_,_,done,info=env.step(park.air_to_action(air[:,t]))
            np.testing.assert_allclose(air[:,t],info["air"],atol=1e-7,rtol=0)
            nh.append(env.state[:,0].copy())
            do.append(env.state[:,2:].max(1))
        assert done
        for i,(name,flow) in enumerate(profiles.items()):
            rows=slice(i*len(record),(i+1)*len(record))
            file=folder/f"{name}_{seed}.npz"
            tmp=file.with_suffix(".part.npz")
            np.savez_compressed(tmp,day=[d for d,_ in episodes],member=[m for _,m in episodes],
                                air=flow,nh4=np.stack(nh,axis=1)[rows],max_do=np.stack(do,axis=1)[rows])
            tmp.replace(file)
        print(world,seed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("world",choices=("raw","refit"))
    a=p.parse_args();run(a.root,a.world)
