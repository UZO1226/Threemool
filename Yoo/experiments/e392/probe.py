"""Execute one common guarded action before branching on the remaining five steps."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e380"))
import archive

pi = archive.pi
NAMES = archive.NAMES
PREFIX = ("cut","off")
PROJECT = "e392_single_step_probe"


def run(root,seed):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    for stage,world in ((s,w) for s in ("fit","check") for w in pi.WORLDS):
        day,member,codes,arms = archive.directions.load(root,seed,stage,world)
        starts = np.where(codes,6*((codes-1)//3)+12,120)
        active = np.flatnonzero(codes)
        rows = np.arange(len(day))
        for first in PREFIX:
            dest = study.out/stage/world/(first+".npz")
            if dest.exists():
                continue
            prefix = arms[first]
            before_end = np.arange(120) <= starts[:,None]
            paths = []
            for j,suffix in enumerate(NAMES):
                same = np.ones(len(day),bool)
                same[active] = prefix[active,starts[active],0] == arms[suffix][active,starts[active],0]
                if same.all():
                    path = arms[suffix]
                else:
                    def switch(t, obs, log, base, goal, candidate, allowed):
                        mode = np.where(t==starts,NAMES.index(first),j)
                        enabled = (((mode&1)>0)&(candidate<base)) | (((mode&2)>0)&(candidate>base))
                        return (t>=starts)&(t<starts+6)&enabled
                    path,audit = pi.simulate(study,world,study.dates[stage],codes,"both",initial_pulse=False,
                                             recovery_switch=switch)
                    after = np.arange(120)>=starts[:,None]+6
                    np.testing.assert_array_equal(path[:,:,0][after],audit[:,:,0][after])
                np.testing.assert_array_equal(path[before_end],prefix[before_end])
                np.testing.assert_array_equal(path[same],arms[suffix][same])
                paths.append(path)
            cut = np.minimum(starts,119)
            observed = np.column_stack((prefix[rows,cut],prefix[rows,cut,1:]-prefix[rows,cut-1,1:]))
            observed[codes==0] = 0.
            dest.parent.mkdir(parents=True,exist_ok=True)
            pi.publish(dest,day=day,member=member,code=codes,paths=np.stack(paths),observed=observed)
            print(seed,stage,world,first,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
