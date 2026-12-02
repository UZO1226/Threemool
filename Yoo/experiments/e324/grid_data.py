"""Measure intermediate-start pulse outcomes in each archived date's original simulation batch."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import sys
import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/"e292"))
from calendar_dates import HistoricalStudy, WORLDS, evaluate, options, park, publish
from run_stopping import collect, costs, physical_step, recovery_brake
from profiles import PROFILES

PROJECT = "e324_interleaved_starts"
STEPS = tuple(range(0,84,6))
ODD = STEPS[1::2]


def factor(codes, step):
    """A code of 1..42 orders one 12-transition pulse at a six-transition grid point."""
    begins = 6*((codes-1)//3)
    age = step - begins
    active = (codes>0) & (age>=0) & (age<12)
    return np.where(active, PROFILES[(codes-1)%3+1, (age>=6).astype(int)], 1000)


@torch.no_grad()
def rollout(study, world, dates, selector):
    episodes=park.choices.old.all_episodes(dates,5)
    env=study.envs[world]
    env.reset(episodes)
    guard=recovery_brake(study.forecast)
    codes=np.zeros(len(episodes),int)
    values, factors, signals=[],[],[]
    for step in range(env.T):
        if step in STEPS:
            sensors=env.obs()[:,[5,9]]
            np.testing.assert_array_equal(sensors,np.repeat(sensors[::5],5,axis=0))
            signals.append(sensors[::5].copy())
            request=np.repeat(selector(step//6,sensors[::5]),5)
            new=request>0
            assert not codes[new].any() and ((request[new]-1)//3==step//6).all()
            codes[new]=request[new]
        scale=factor(codes,step)
        factors.append(scale)
        values.append(physical_step(study,env,guard,scale))
    air,nh4,oxygen=np.stack(values,axis=1).transpose(2,0,1)
    return dict(day=np.repeat(dates,5),member=env.member.copy(),code=codes,scale=np.stack(factors,axis=1),
                readings=np.stack(signals,axis=1),air=air,nh4=nh4,max_do=oxygen)


def probe():
    ids=np.array([0,1,5,42])
    scales=np.stack([factor(ids,t) for t in range(95)],axis=1)
    for i,code in enumerate(ids):
        expected=np.full(95,1000)
        if code:
            start=(code-1)//3*6
            expected[start:start+12]=np.repeat(PROFILES[(code-1)%3+1],6)
        np.testing.assert_array_equal(scales[i],expected)


def prepare(root, seed):
    study=HistoricalStudy(seed,root/PROJECT)
    parent=root/"e292_calendar_coverage"/f"s{seed}"
    with np.load(parent/"model_all_84.npz") as saved:
        dates=saved["day"]
    assert len(set(dates))==84
    with (study.out/".train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for world in WORLDS:
            batches=defaultdict(list)
            folder=study.out/"training"/world
            folder.mkdir(parents=True,exist_ok=True)
            for day in dates:
                with np.load(parent/"training"/world/f"{day}.npz") as old:
                    batch=tuple(old["weekly_batch"]) if "weekly_batch" in old else tuple(study.dates["fit"])
                assert day in batch and len(batch)==12
                batches[batch].append(day)
            for batch,required in batches.items():
                missing=[]
                for day in required:
                    path=folder/f"{day}.npz"
                    if path.exists():
                        with np.load(path) as saved:
                            assert saved["day"].item()==day and saved["outcomes"].shape==(5,22,4)
                            np.testing.assert_array_equal(saved["weekly_batch"],batch)
                    else:
                        missing.append(day)
                if not missing:
                    continue
                study.dates["intermediate"]=list(batch)
                episodes=park.choices.old.all_episodes(batch,5)
                base=evaluate(study,study.envs[world],episodes,"neutral",None)
                raw=collect(study,"intermediate",world,base,starts=ODD)
                direct=rollout(study,world,batch,lambda slot,x: np.full(len(x),42 if slot==13 else 0))
                for day in missing:
                    idx=np.flatnonzero(raw["day"]==day)
                    np.testing.assert_array_equal(raw["member"][idx],np.arange(5))
                    sensors=raw["obs"][:,idx][:,:,[5,9]]
                    np.testing.assert_array_equal(sensors,np.repeat(sensors[:,:1],5,axis=1))
                    recorded=np.asarray(study.days[day]["exo"])[list(ODD)][:,[0,4]]
                    expected=np.asarray(recorded/[1000.,50.],dtype=np.float32)
                    np.testing.assert_array_equal(sensors[:,0],expected)
                    row=dict(day=np.array(day),member=raw["member"][idx],readings=expected,
                             volume=raw["volume"][idx],outcomes=options(raw["delta"][:,idx]))
                    with np.load(parent/"training"/world/f"{day}.npz") as old:
                        np.testing.assert_array_equal(row["member"],old["member"])
                        np.testing.assert_allclose(row["volume"],old["volume"],atol=1e-9,rtol=0)
                    mask=base["day"]==day
                    value=lambda arr: costs(np.stack([arr[k][mask] for k in ("air","nh4","max_do")],axis=2))
                    measured=value(direct)-value(base)
                    measured[:,0]*=-1
                    measured[:,3]/=95.
                    np.testing.assert_allclose(measured,row["outcomes"][:,21],atol=1e-9,rtol=0)
                    publish(folder/f"{day}.npz",**row,weekly_batch=np.asarray(batch))
                print(seed,world,"verified intermediate costs for",len(missing),"dates",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    args=p.parse_args()
    probe()
    prepare(args.root,args.seed)
