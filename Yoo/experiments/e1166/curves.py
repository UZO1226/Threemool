"""Replay nine fixed quantiles with the same decision routine as the original policies."""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1165"))
from adaptive import ROOT, REF, KINDS, MODES, worlds
OLD=worlds.replay.prev.old
GRID=np.array([2.5,5,7.5,10,12.5,15,20,25,35])
ARMS=("F","H","N")
OUT=Path(os.getenv("E1166_OUT",ROOT/"e1166"))


def run(fit):
    torch.set_num_threads(1)
    bank=REF.bank()
    with np.load(ROOT/"e1165/cal.npz") as cal:
        thresholds=np.quantile(cal["score"],GRID/100,axis=-1)
        train=cal["day"]
    with np.load(REF.OUT/"calibration.npz") as z:
        ref=dict(z)
    _,_,source,floor=REF.T.base.world("raw")
    source.dyn,digest=worlds.replay.dynamics(source,fit)
    fb=joblib.load(ROOT/"e225/feedback.joblib")
    with np.load(ROOT/f"e1137/fit_{fit}.npz") as orig:
        days=orig["day"]
        assert max(train)<min(days) and digest==orig["digest"]
        clock=orig["frac"][2,0]
        labels=list(zip(orig["arm"],orig["setting"]))
        old_ids=[labels.index((a,q)) for a in ARMS for q in (20,25,35)]
        neutral_and_old=orig["trace"][[0,2]][:,[0,*old_ids]]
        old_flags=orig["actions"][[0,2]][:,old_ids,:,1:]
    episodes=[(d,m) for d in days for m in range(5)]
    by_world=[]; flag_world=[]
    for w,mode in enumerate(MODES):
        env=worlds.environment(source,mode,days,clock)
        outcomes=[]; decisions=[]
        # The original routine indexes each supplied cutoff table by a slot label.
        # Bind at most five new rows per call, then store their actual quantiles.
        for start in range(0,len(GRID),len(OLD.QUANTILES)):
            block=thresholds[start:start+len(OLD.QUANTILES)]
            slots=OLD.QUANTILES[:len(block)]
            rules=[("B",0,False)]+[(a,slot,True) for a in ARMS for slot in slots]
            cuts={kind:block[:,k] for k,kind in enumerate(KINDS)}
            obs=env.reset(episodes*len(rules))
            traces,flags=OLD.replay_rules(env,floor,fb,obs,rules,bank,ref,cuts,{},len(episodes))
            np.testing.assert_array_equal(traces[0],neutral_and_old[w,0])
            n=len(episodes)
            trace=traces[1:].reshape(3,len(block),n,95,3)
            issued=flags[1:,:,1:].reshape(3,len(block),n,6)
            for j,q in enumerate(GRID[start:start+len(block)]):
                if q in (20,25,35):
                    k=(20,25,35).index(q)
                    np.testing.assert_array_equal(trace[:,j],neutral_and_old[w,1+k::3])
                    np.testing.assert_array_equal(issued[:,j],old_flags[w,k::3])
            outcomes.append(REF.metrics(trace))
            decisions.append(issued)
        by_world.append(np.concatenate(outcomes,axis=1))
        flag_world.append(np.concatenate(decisions,axis=1))
    outcome=np.stack(by_world)
    flags=np.stack(flag_world)
    codes=flags @ (1<<np.arange(6))
    neutral=REF.metrics(neutral_and_old[:,0])
    with np.load(ROOT/f"e1164/fit_{fit}.npz") as lib:
        assert digest==lib["digest"]
        np.testing.assert_array_equal(days,lib["day"])
        for w,table in enumerate(lib["library"]):
            np.testing.assert_array_equal(outcome[w],table[codes[w],np.arange(len(episodes))])
            np.testing.assert_array_equal(neutral[w],table[0])
    OUT.mkdir(parents=True,exist_ok=True)
    tmp=OUT/f"fit_{fit}.part.npz"
    np.savez_compressed(tmp,day=days,fit=fit,world=MODES,arm=ARMS,q=GRID,digest=digest,
                        metrics=outcome,code=codes,neutral=neutral)
    tmp.replace(OUT/f"fit_{fit}.npz")
    print(fit,"all quantiles matched schedule library; neutral and published paths exact",flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
