"""Simulate the bounded 75-minute correction for all six reached prefixes."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e665 import followup as prev

endpoint, reached, pi = prev.endpoint, prev.reached, prev.pi
PROJECT = "e666_full_recovery_paths"


def sources(root,key,inputs):
    day,member,code,current,off,release,corrected,opposite = prev.context(root,key,inputs)
    _,_,menu,_,_,_ = reached.options.cell(root,key,*inputs[:2])
    raw = menu[:6]
    rr = np.arange(len(day))
    np.testing.assert_array_equal(raw[current,rr],release)
    np.testing.assert_array_equal(raw[current^1,rr],opposite)
    suffix = Path(f"s{key[0]}")/f"{key[1]}_{key[2]}.npz"
    with np.load(root/prev.PROJECT/suffix) as f:
        for k,v in (("day",day),("member",member),("code",code),("current",current)):
            np.testing.assert_array_equal(f[k],v)
        rev = f["trace"]
    return day,member,code,current,off,raw,[(release,corrected),(opposite,rev),(menu[6],menu[9])]


def matching(raw,source,before):
    return ((raw==source[None]).all(axis=-1)|~before[None]).all(axis=-1)


def update(raw,source,corrected,before,known,traces):
    same = matching(raw,source,before)
    overlap = same & known
    i,j = np.where(overlap)
    np.testing.assert_array_equal(traces[i,j],corrected[j])
    i,j = np.where(same)
    traces[i,j] = corrected[j]
    known |= same


def validate(raw,traces,code,known_sources):
    before = np.arange(120)<endpoint.offsets(code)[:,None]
    assert np.isfinite(traces).all() and traces.shape==raw.shape
    for i,trace in enumerate(traces):
        np.testing.assert_array_equal(trace[before],raw[i][before])
        for source,corrected in known_sources+list(zip(raw[:i],traces[:i])):
            same = matching(raw[i:i+1],source,before)[0]
            np.testing.assert_array_equal(trace[same],corrected[same])


def run(root,seed,pilot):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    inputs = reached.logs()
    for stage in ("fit","check"):
        for world in ("refit","raw"):
            key = seed,stage,world
            day,member,code,current,off,raw,sources_used = sources(root,key,inputs)
            dest = study.out/f"{stage}_{world}.npz"
            before = np.arange(120)<endpoint.offsets(code)[:,None]
            rr = np.arange(len(code))
            if dest.exists():
                with np.load(dest) as f:
                    for k,v in (("day",day),("member",member),("code",code),("current",current)):
                        np.testing.assert_array_equal(f[k],v)
                    traces,batches = f["traces"],f["batches"]
            else:
                traces = np.full_like(raw,np.nan)
                known = np.zeros(raw.shape[:2],bool)
                for source,corrected in sources_used:
                    update(raw,source,corrected,before,known,traces)
                batches = 0
                while not known.all():
                    targets = (~known).argmax(axis=0)
                    reference = raw[targets,rr]
                    trace,audit,count = endpoint.simulate(study,key,code,reference,"fixed")
                    direction,_ = endpoint.durations(trace,code)
                    np.testing.assert_array_equal(count,endpoint.STEPS*(direction!=0))
                    endpoint.validate(trace,audit,count,code,reference,direction)
                    update(raw,reference,trace,before,known,traces)
                    batches += 1
                    assert batches<=4
            validate(raw,traces,code,sources_used)
            if not dest.exists():
                pi.publish(dest,day=day,member=member,code=code,current=current,traces=traces,batches=batches)
            print(*key,int(batches),"new batches verified",flush=True)
            if pilot:
                return


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.seed,args.pilot)
