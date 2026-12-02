"""Collect paired continuation costs and the common observed response to the first 15 minutes."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e380"))
import archive

PROJECT = "e393_probe_costs"
NAMES = archive.NAMES


def response(trace, starts):
    rows = np.arange(len(starts))
    t = np.minimum(starts,119)
    before = trace[rows,t-1,1:].astype(np.float32).astype(float)
    after = trace[rows,t,1:].astype(np.float32).astype(float)
    out = np.column_stack((trace[rows,t,0], after-before))
    out[starts==120] = 0.
    return out


def collect(root,seed,*,prefix="cut",project=PROJECT):
    first_mode = NAMES.index(prefix)
    assert prefix in ("cut","off")
    study = archive.pi.HistoricalStudy(seed,root/project)
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for world in archive.pi.WORLDS:
            source = root/archive.PROJECT/f"s{seed}"/world
            signals = root/"e385_start_authority"/f"s{seed}"/world
            dest = study.out/world
            dest.mkdir(exist_ok=True)
            groups, codes_by_day = defaultdict(list), {}
            for file in sorted(source.glob("*.npz")):
                with np.load(file) as f:
                    np.testing.assert_array_equal(f["day"],[file.stem]*5)
                    np.testing.assert_array_equal(f["member"],np.arange(5))
                    codes_by_day[file.stem] = int(f["code"][0])
                    if not (dest/file.name).exists():
                        groups[tuple(f["batch"])].append(file.stem)
            assert len(codes_by_day)==83
            for batch,requested in groups.items():
                day = np.repeat(batch,5)
                codes = np.repeat([codes_by_day.get(d,0) for d in batch],5)
                starts = np.where(codes,6*((codes-1)//3)+12,120)
                following = {d:archive.successor(d) if d in codes_by_day else d for d in batch}
                values = {}
                first_obs = None
                for action in (a for a in NAMES if a != prefix):
                    j = NAMES.index(action)
                    def switch(t, obs, log, base, goal, candidate, available):
                        mode = np.where(t==starts,first_mode,j)
                        take = (((mode&1)>0)&(candidate<base)) | (((mode&2)>0)&(candidate>base))
                        return (t>=starts)&(t<starts+6)&take
                    path,audit = archive.pi.simulate(study,world,batch,codes,"both",initial_pulse=False,
                                                     recovery_switch=switch,following=following)
                    signal = response(path,starts)
                    if first_obs is None:
                        first_obs = signal
                    else:
                        np.testing.assert_array_equal(signal,first_obs)
                    closed = np.arange(120)>=starts[:,None]+6
                    np.testing.assert_array_equal(path[:,:,0][closed],audit[:,:,0][closed])
                    values[action] = np.stack([archive.physical(path,end) for end in (95,120)],axis=1)
                for d in requested:
                    rows = day==d
                    with np.load(source/(d+".npz")) as old, np.load(signals/(d+".npz")) as initial:
                        for field,expected in (("day",day[rows]),("member",np.arange(5)),("code",codes[rows])):
                            np.testing.assert_array_equal(old[field],expected)
                            np.testing.assert_array_equal(initial[field],expected)
                        auth = initial["authority"]
                        delta = auth[:,2]
                        initial_changes = (np.zeros(5),np.minimum(delta,0.),np.maximum(delta,0.),delta)
                        first_change = initial_changes[first_mode]
                        first = auth[:,0] + first_change
                        np.testing.assert_array_equal(first,first_obs[rows,0])
                        original = old["cost"]
                        new = np.stack([original[first_mode] if a==prefix else values[a][rows] for a in NAMES])
                        for j,change in enumerate(initial_changes):
                            same = change==first_change
                            np.testing.assert_array_equal(new[j,same],original[j,same])
                        if prefix=="off":
                            with np.load(root/PROJECT/f"s{seed}"/world/(d+".npz")) as cut:
                                same = first_change==initial_changes[1]
                                np.testing.assert_array_equal(new[:,same],cut["cost"][:,same])
                                np.testing.assert_array_equal(first_obs[rows][same],cut["response"][same])
                        archive.pi.publish(dest/(d+".npz"),day=old["day"],member=old["member"],code=codes[rows],
                                           response=first_obs[rows],cost=new)
                print(seed,world,requested[0],len(requested),"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    collect(args.root,args.seed)
