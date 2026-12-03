"""Collect both 30-minute supplies and all admissible continuations on auxiliary days."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e680 import replay

pi = replay.pi
PROJECT = "e681_both_first_supplies"
ORDER = np.array([12*first+4*rank+2*high+correct
                  for first in (0,1) for rank in (2,0,1) for high in (0,1) for correct in (1,0)])


def feasible(audit,rows,t):
    base,goal,candidate = audit[rows,t].T
    target = pi.limits(base,goal,"both")
    delivered = np.where(pi.inside(candidate-base,target-base),candidate,base)
    return np.column_stack((np.minimum(base,delivered),np.maximum(base,delivered)))


def equivalents(audit,trace,ends,t30,ids):
    rows = np.arange(len(ids))
    first = feasible(audit,rows,t30)
    last = feasible(audit,rows,t30+2)
    np.testing.assert_array_equal(ends,feasible(audit,rows,t30+1))
    mid = np.where(ends[:,0]==ends[:,1],ends[:,0],np.nan)
    tested = ids%12//4==2
    mid[tested] = trace[rows[tested],t30[tested]+1,0]
    offers = np.column_stack((ends,mid))
    six = t30[:,None]+3+np.arange(replay.native.endpoint.STEPS)
    no_adjustment = (ids%2==1)&(audit[rows[:,None],six,0]==trace[rows[:,None],six,0]).all(axis=1)
    labels = np.arange(24)
    same = ((first[:,labels//12]==trace[rows,t30,0,None])
            & (offers[:,labels%12//4]==trace[rows,t30+1,0,None])
            & (last[:,labels//2%2]==trace[rows,t30+2,0,None])
            & ((ids[:,None]%2==labels%2)|no_adjustment[:,None]))
    assert same[rows,ids].all()
    return same,first[:,1]-first[:,0]


def simulate_ids(study,world,batch,code,assigned,following,record=False):
    both = np.ones(len(code),bool)
    return replay.simulate(study,world,batch,code,assigned//12==1,both,both,assigned%12,
                           following,return_audit=record)


def raw_paths(study,world,batch,code,valid,following,reference):
    active = np.flatnonzero(code>0)
    assert valid[active].all()
    active_local = reference["code"]>0
    width = reference["width"][active_local]
    t30 = 14+6*((code[active]-1)//3)
    rr = np.arange(len(active))
    paths = np.empty((24,len(active),120,3),dtype=float)
    witness = np.full((len(active),24),-1,dtype=np.int8)
    rounds = 0
    while (witness<0).any():
        ids = ORDER[(witness[:,ORDER]<0).argmax(axis=1)]
        assigned = np.zeros(len(code),int)
        assigned[active] = ids
        trace,ends,audit = simulate_ids(study,world,batch,code,assigned,following,True)
        observed = trace[active]
        proof,gap = equivalents(audit[active],observed,ends[active],t30,ids)
        np.testing.assert_array_equal(gap,width[:,0])
        reached_low = (ids<12)|(gap==0)
        chosen = ends[active][reached_low]
        np.testing.assert_array_equal(chosen[:,1]-chosen[:,0],width[reached_low,1])
        known_row,known_arm = np.where(proof & (witness>=0))
        np.testing.assert_array_equal(paths[known_arm,known_row],observed[known_row])
        new_row,new_arm = np.where(proof & (witness<0))
        assert len(new_arm)>0
        paths[new_arm,new_row] = observed[new_row]
        witness[new_row,new_arm] = ids[new_row]
        rounds += 1
        assert rounds<=24
    # A different simultaneous assignment uses the original batch geometry.
    assigned = np.zeros(len(code),int)
    assigned[active] = (rr+7)%24
    independent,_ = simulate_ids(study,world,batch,code,assigned,following)
    np.testing.assert_array_equal(paths[assigned[active],rr],independent[active])
    np.testing.assert_array_equal(independent[valid][~active_local],reference["neutral"][~active_local])
    return paths,witness,rounds


def verify(paths,code,ref):
    rows = np.arange(len(code))
    if not len(rows):
        return
    t30 = 14+6*((code-1)//3)
    early = np.arange(120)<t30[:,None]
    initial = np.arange(120)<(t30[:,None]-2)
    off = ref["neutral"][ref["code"]>0]
    np.testing.assert_array_equal(paths[0][initial],off[initial])
    selected = ref["eligible"][ref["code"]>0]
    for j,path in enumerate(paths):
        np.testing.assert_array_equal(path[early],paths[0][early])
        for n,when in ((12,1),(4,2),(2,3)):
            before = np.arange(120)<(t30[:,None]+when)
            np.testing.assert_array_equal(path[before],paths[j//n*n][before])
        np.testing.assert_array_equal(path[selected],ref["traces"][j%4])
    gap = paths[12,rows,t30,0]-paths[0,rows,t30,0]
    np.testing.assert_array_equal(gap,ref["width"][ref["code"]>0,0])
    for a in (0,12):
        low,high,mid = (paths[a+k,rows,t30+1,0] for k in (0,4,8))
        assert ((low<=mid)&(mid<=high)).all()
        for k in (0,4,8):
            assert (paths[a+k,rows,t30+2,0]<=paths[a+k+2,rows,t30+2,0]).all()
    eq30 = gap==0
    np.testing.assert_array_equal(paths[:12,eq30],paths[12:,eq30])


def run(root,seed,pilot,worlds=("raw","refit"),batch_id=None):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    for world in worlds:
        folder = root/"e380_action_values"/f"s{seed}"/world
        available = {p.stem for p in folder.glob("*.npz")}
        dest = study.out/world
        dest.mkdir(exist_ok=True)
        parent = root/"e678_unique_prefix_donors"/f"s{seed}"/world
        selected = 2 if pilot else batch_id
        sources = sorted(parent.glob("batch_*.npz")) if selected is None else [parent/f"batch_{selected}.npz"]
        for src in sources:
            with np.load(src) as f:
                ref = {k:f[k] for k in f.files}
            with np.load(folder/f"{ref['day'][0]}.npz") as f:
                batch = list(f["batch"])
            days = np.repeat(batch,5)
            members = np.tile(np.arange(5),len(batch))
            valid = np.isin(days,ref["day"])
            np.testing.assert_array_equal(days[valid],ref["day"])
            np.testing.assert_array_equal(members[valid],ref["member"])
            code = np.zeros(len(days),int)
            code[valid] = ref["code"]
            following = {d:str(np.datetime64(d)+np.timedelta64(1,"D")) if d in available else d for d in batch}
            rows = code>0
            out = dest/src.name
            with (dest/(src.stem+".lock")).open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if out.exists():
                    with np.load(out) as f:
                        for k,v in (("day",days[rows]),("member",members[rows]),("code",code[rows])):
                            np.testing.assert_array_equal(f[k],v)
                        paths,witness,rounds = f["paths"],f["witness"],int(f["rounds"])
                else:
                    paths,witness,rounds = raw_paths(study,world,batch,code,valid,following,ref)
                assert paths.shape==(24,sum(rows),120,3) and np.isfinite(paths).all()
                assert witness.shape==(sum(rows),24) and ((0<=witness)&(witness<24)).all()
                verify(paths,code[rows],ref)
                if not out.exists():
                    pi.publish(out,day=days[rows],member=members[rows],code=code[rows],
                               paths=paths,witness=witness,rounds=rounds)
            print(seed,world,src.stem,int(rows.sum()),rounds,"active rows, batch replays verified",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--pilot",action="store_true")
    group.add_argument("--batch",type=int,choices=range(6))
    p.add_argument("--world",choices=("raw","refit"))
    a=p.parse_args()
    run(a.root,a.seed,a.pilot,(a.world,) if a.world else ("raw","refit"),a.batch)
