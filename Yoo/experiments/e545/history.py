"""Collect exact historical half-dose and four-high physical continuations."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e543 import first_dose as first
sys.path.insert(0,str(HERE.parent/"e422"))
import collect as old

PROJECT = "e545_guarded_replanning"


def run(root,seed,world,pilot):
    study = first.pi.HistoricalStudy(seed,root/PROJECT)
    _,schedule = old.archive.frozen(root,seed,study)
    folder = f"s{seed}"
    dest = study.out/world
    dest.mkdir(exist_ok=True)
    for source in sorted((root/old.PROJECT/folder/world).glob("batch_*.npz")):
        with np.load(source) as f:
            days,members,codes = (f[k] for k in ("day","member","code"))
            base_paths,base_masks = f["paths"],f["masks"]
            nodes = f["actions"]
        with np.load(root/old.archive.PROJECT/folder/world/f"{days[0]}.npz") as f:
            batch = tuple(f["batch"])
        day = np.repeat(batch,5)
        code = np.repeat([schedule.get(d,0) for d in batch],5)
        rr = np.flatnonzero(np.isin(day,days))
        np.testing.assert_array_equal(day[rr],days)
        np.testing.assert_array_equal(np.tile(np.arange(5),len(batch))[rr],members)
        np.testing.assert_array_equal(code[rr],codes)
        following = {d:old.archive.successor(d) if d in schedule else d for d in batch}
        start = np.where(code,12+6*((code-1)//3),120)
        for j in (15,*range(8)):
            target = dest/f"{source.stem}_{j}.npz"
            if target.exists():
                continue
            first_bit = j%2
            mask = 15 if j==15 else first_bit+4*(j//2)
            def choose(t,obs,log,base,goal,candidate,accepted):
                slot = t-start-2
                high = (mask & (1 << np.clip(slot,0,3))) != 0
                allow = np.where(high,candidate>base,candidate<base)
                if j!=15:
                    allow |= slot==1
                return ((slot==-2)&(candidate<base)) | ((slot>=0)&(slot<4)&allow)
            def weight(t):
                return np.where((t==start+3)&(j!=15),.5,1.)
            tr,audit = first.pi.simulate(study,world,batch,code,"both",initial_pulse=False,
                                         recovery_switch=choose,recovery_weight=weight,following=following)
            trace = tr[rr]
            before = np.arange(120)[None,:] < (start[rr]+3)[:,None]
            ref = base_paths[np.flatnonzero(base_masks==first_bit)[0]]
            np.testing.assert_array_equal(trace[before],ref[before])
            r = np.flatnonzero(codes)
            k = start[rr[r]]+3
            b,g,c = audit[rr[r],k].T
            np.testing.assert_array_equal(b,nodes[1+first_bit,r,4])
            wanted = first.pi.limits(b,g,"both")
            if j != 15:
                wanted = b+.5*(wanted-b)
            ok = first.pi.inside(c-b,wanted-b)
            if j==15:
                ok &= c>b
            np.testing.assert_array_equal(trace[r,k,0],np.where(ok,c,b))
            assert np.isfinite(trace).all()
            first.pi.publish(target,day=days,member=members,code=codes,trace=trace)
        print(seed,world,source.stem,"historical flows verified",flush=True)
        if pilot:
            return


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",required=True,type=int,choices=range(10,15))
    p.add_argument("--world",required=True,choices=("raw","refit"))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    run(a.root,a.seed,a.world,a.pilot)
