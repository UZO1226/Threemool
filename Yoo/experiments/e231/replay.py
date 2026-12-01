"""Run paired block perturbations on fixed DARROW trajectories."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e229"))
from residual import ROOT, world, simulate, metrics

OUT = ROOT/"e231"
DOSES = (1e-6, .0001, .001, .01)
SEEDS = range(23100,23108)


def run(w, split, mode):
    folder=OUT/w/split/mode
    folder.mkdir(parents=True,exist_ok=True)
    train, dev, env, floor = world(w)
    dates = train if split=="train" else dev
    count = 4 if split=="train" else 5
    pairs=[(d,m) for d in dates for m in range(count)]
    model=joblib.load(ROOT/"e225/feedback.joblib")
    def evaluate(scales):
        env.reset(pairs)
        trace=simulate(env,floor,model,scales,feedback=mode=="feedback",record=mode=="record")[0]
        return trace
    n=len(pairs)
    one=np.ones((n,1,8))
    neutral=evaluate(one)
    np.testing.assert_array_equal(neutral,evaluate(one))
    if split=="dev":
        with np.load(ROOT/f"e229/eval/{w}/controls.npz") as z:
            assert list(zip(z["day"],z["member"]))==pairs
            np.testing.assert_allclose(neutral[:,0],z["neutral" if mode=="feedback" else "record"],rtol=0,atol=1e-8)
    elif w=="raw" and mode=="feedback":
        with np.load(ROOT/"e229/neutral.npz") as z:
            np.testing.assert_allclose(neutral[:,0],z["trace"],rtol=0,atol=1e-8)
    np.savez_compressed(folder/"base.npz",trace=neutral[:,0],day=[d for d,m in pairs],member=[m for d,m in pairs])
    draws=np.stack([np.random.default_rng(s).standard_normal((len(dates),7)) for s in SEEDS],axis=1)
    noise=np.repeat(draws,count,axis=0)
    for key,shift in [(str(d),noise*d) for d in DOSES]+[("minus",np.full((n,1,7),-.003)),("plus",np.full((n,1,7),.003))]:
        # Preserve a single daily block command across simulated members.
        scales=np.ones((n,shift.shape[1],8))
        scales[:,:,:7]=np.clip(1+shift,.7,1.3)
        h=evaluate(scales)
        np.savez_compressed(folder/f"{key}.npz",metrics=metrics(h),scales=scales,check=h[:count])
        print(w,split,mode,key,"complete",flush=True)
    if split=="dev" and mode=="feedback":
        p=pd.read_csv(HERE/"selected.csv",float_precision="round_trip").query("world==@w")
        assert list(p.day)==dates[::2]
        factors=p[[f"b{i}" for i in range(8)]].to_numpy()
        scales=np.repeat(factors,2*count,axis=0)[:,None,:]
        h=evaluate(scales)
        np.savez_compressed(folder/"selected.npz",trace=h[:,0],scales=scales[:,0])


if __name__=="__main__":
    run(*sys.argv[1:])
