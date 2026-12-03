"""Evaluate original, two-cut and equal-count schedules on the paired worlds."""
import os
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1137"))
import worlds
ROOT = worlds.ROOT
OUT = Path(os.getenv("E1164_OUT", ROOT / "e1164"))
BITS = 1 << np.arange(6)
MASKS = (np.arange(64)[:, None] & BITS) != 0
SIZES = MASKS.sum(axis=1)
NAMES = ("neutral","F","F_cap","H","H_cap","N","N_cap","matched_recorded","matched_clock")


def clock_library(env, floor, controller, days):
    episodes = [(d,m) for d in days for m in range(5)]
    parts = []
    for start in range(0,64,8):
        masks = MASKS[start:start+8]
        env.reset(episodes * len(masks))
        trace = np.empty((len(masks),len(episodes),95,3))
        for t in range(95):
            stage = t//12-1
            scale = np.repeat(np.where(masks[:,stage],.9,1.),len(episodes)) if 0<=stage<6 else 1.
            _, values = worlds.REF.T.p.advance(env,controller,scale,floor)
            trace[:,:,t] = values.reshape(len(masks),len(episodes),3)
        parts.append(worlds.REF.metrics(trace))
    return np.concatenate(parts)


def run(fit):
    _,_,source,floor = worlds.REF.T.base.world("raw")
    source.dyn,digest = worlds.replay.dynamics(source,fit)
    controller = joblib.load(ROOT/"e225/feedback.joblib")
    with np.load(ROOT/f"e1137/fit_{fit}.npz") as archived, np.load(ROOT/f"e1156/run_4_{fit}.npz") as saved:
        days = archived["day"]
        np.testing.assert_array_equal(days,saved["day"])
        assert digest == saved["digest"] == archived["digest"]
        ids = list(zip(archived["arm"],archived["setting"]))
        idx = [ids.index((a,20)) for a in ("F","H","N")]
        flags = archived["actions"][[0,2]][:,idx,:,1:]
        profile = archived["frac"][2,0]
        np.testing.assert_array_equal(archived["frac"][2],np.broadcast_to(profile,(len(days),*profile.shape)))
        native = worlds.REF.metrics(archived["trace"][[0,2]][:,[ids.index(("B",0)),*idx,ids.index(("U",10))]])
        recorded = saved["library"]
    env = worlds.environment(source,"clock",days,profile)
    libs = np.stack([recorded,clock_library(env,floor,controller,days)])
    n = len(days)*5
    assert libs.shape == (2,64,n,4) and np.isfinite(libs).all()
    codes = flags @ BITS
    cap = (flags & (np.cumsum(flags,axis=-1)<=2)) @ BITS
    target = np.minimum(SIZES[codes[0,0]],SIZES[codes[1,0]])
    rows = np.arange(n)
    panels = []
    for w,lib in enumerate(libs):
        panel = [lib[0]]
        np.testing.assert_array_equal(lib[[0,63]],native[w,[0,4]])
        for a in range(3):
            full = lib[codes[w,a],rows]
            np.testing.assert_array_equal(full,native[w,a+1])
            panel.extend([full,lib[cap[w,a],rows]])
        for src in range(2):
            universe = codes[src,0]
            choices = np.arange(64)[:,None]
            keep = ((choices & universe)==choices) & (SIZES[:,None]==target)
            assert keep.any(axis=0).all()
            panel.append(np.einsum("kn,knm->nm",keep/keep.sum(axis=0),lib))
        panels.append(panel)
    OUT.mkdir(exist_ok=True,parents=True)
    tmp=OUT/f"fit_{fit}.part.npz"
    np.savez_compressed(tmp,fit=fit,day=days,world=("recorded","clock"),arm=NAMES,library=libs,
                        original=codes,cap=cap,target=target,panel=panels,digest=digest)
    tmp.replace(OUT/f"fit_{fit}.npz")
    print(fit,"two libraries complete; neutral, all-cut and all native metrics matched",flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
