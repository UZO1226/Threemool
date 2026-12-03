"""Replay logged inputs with three matched noon states in the policy evaluation models."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1137"))
import worlds

ROOT = worlds.ROOT
OUT = Path(os.environ.get("E1170_OUT",ROOT/"e1170"))
TABLES = Path(os.environ.get("E1170_TABLES",HERE))
FITS = range(113101,113109)


def run(fit):
    _,_,env,_ = worlds.REF.T.base.world("raw")
    if fit==0:
        dyn,digest = worlds.REF.load_dynamics(env,0)
    else:
        dyn,digest = worlds.replay.dynamics(env,fit)
    for period in ("held","dev_raw"):
        with np.load(ROOT/f"e1122/{period}_0.npz") as reference:
            days = reference["day"]
            truth = reference["state"]
            zone = reference["zone"]
            assert len(days)==27
            for key, expected in (("state",truth),("zone",zone)):
                np.testing.assert_array_equal(expected,np.stack([env.day_data[d][key] for d in days]))
            exo = np.stack([env.day_data[d]["exo"] for d in days])
            actual = np.repeat(truth,5,axis=0)
            commands = np.repeat(zone,5,axis=0)
            inputs = np.repeat(exo,5,axis=0)
            members = np.tile(np.arange(5),len(days))
            def path(initial, start, stop):
                state = initial.copy()
                trace = []
                for t in range(start,stop):
                    state = dyn.step(state,inputs[:,t],commands[:,t],commands[:,max(0,t-1)],members)
                    trace.append(state)
                return np.stack(trace,axis=1)
            morning = path(actual[:,0],0,95)
            partial = morning[:,47].copy()
            partial[:,0] = actual[:,48,0]
            single = path(partial,48,95)
            full = path(actual[:,48],48,95)
            if fit==0:
                np.testing.assert_array_equal(morning[:,:,0].reshape(27,5,95),reference["free"][:,:,:95])
                slot = list(reference["start"]).index(48)
                np.testing.assert_array_equal(full[:,:24,0].reshape(27,5,24),reference["recorded"][:,slot])
                check = path(morning[:,47],48,95)
                np.testing.assert_array_equal(check,morning[:,48:])
                print(period,"reference morning, noon and uninterrupted restart exact",flush=True)
                continue
        assert all(np.isfinite(x).all() for x in (morning,single,full))
        OUT.mkdir(exist_ok=True,parents=True)
        file = OUT/f"{period}_{fit}.part.npz"
        np.savez_compressed(file,day=days,fit=fit,digest=digest,truth=truth,
                            morning=morning.reshape(27,5,95,5),single=single.reshape(27,5,47,5),
                            full=full.reshape(27,5,47,5))
        file.replace(OUT/f"{period}_{fit}.npz")
        print(fit,period,"27 dates",flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
