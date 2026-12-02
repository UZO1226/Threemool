"""Replay the train dates to measure actuator authority before the continuation."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e403"))
import direction as study
sys.path.insert(0,str(HERE.parent/"e380"))
import archive

PROJECT = "e404_training_authority"


def run(root,seed):
    simulation = study.pi.HistoricalStudy(seed,root/PROJECT)
    with (simulation.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for world in study.pi.WORLDS:
            source = root/archive.PROJECT/f"s{seed}"/world
            dest = simulation.out/world
            dest.mkdir(exist_ok=True)
            groups = defaultdict(list)
            by_day = {}
            for file in sorted(source.glob("*.npz")):
                with np.load(file) as f:
                    np.testing.assert_array_equal(f["day"],[file.stem]*5)
                    by_day[file.stem] = int(f["code"][0])
                    if not (dest/file.name).exists():
                        groups[tuple(f["batch"])].append(file.stem)
            assert len(by_day)==83
            for batch,requested in groups.items():
                days = np.repeat(batch,5)
                codes = np.repeat([by_day.get(d,0) for d in batch],5)
                following = {d:archive.successor(d) if d in by_day else d for d in batch}
                switch,delta,visits = study.measured_callback(codes)
                trace,_ = study.pi.simulate(simulation,world,batch,codes,"both",initial_pulse=False,
                                            recovery_switch=switch,following=following)
                np.testing.assert_array_equal(visits,codes>0)
                actual = np.stack([archive.physical(trace,end) for end in study.capacity.ENDS],axis=1)
                for d in requested:
                    rows = days==d
                    with np.load(source/(d+".npz")) as f:
                        np.testing.assert_array_equal(actual[rows],f["cost"][study.controller.CUT])
                        np.testing.assert_array_equal(codes[rows],f["code"])
                        np.testing.assert_array_equal(f["member"],np.arange(5))
                        study.pi.publish(dest/(d+".npz"),day=f["day"],member=f["member"],code=f["code"],delta=delta[rows])
                print(seed,world,requested[0],len(requested),"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    a=p.parse_args()
    run(a.root,a.seed)
