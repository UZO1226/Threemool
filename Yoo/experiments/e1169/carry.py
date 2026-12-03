"""Factual two-day replay with a paired second-morning state measurement."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1122"))
from replay import base, periods, verify_inputs

ROOT = base.ROOT
OUT = Path(os.environ.get("E1169_OUT", ROOT/"e1169"))
FITS = base.FITS


def simulate(fit, period, daily, dyn, digest, days):
    left = np.flatnonzero(np.diff(days.astype("datetime64[D]")) == np.timedelta64(1, "D"))
    right = left+1
    assert len(left) == {"held":26, "dev_raw":18}[period]
    rows = [daily.day_data[d] for d in days]
    with np.load(ROOT/f"e1122/{period}_{fit}.npz") as previous:
        np.testing.assert_array_equal(days, previous["day"])
        assert previous["digest"] == digest
        truth = np.stack([row["state"] for row in rows])
        zone = np.stack([row["zone"] for row in rows])
        np.testing.assert_array_equal(truth,previous["state"])
        np.testing.assert_array_equal(zone,previous["zone"])
        expected = previous["free"][left]
    exo = np.stack([row["exo"] for row in rows])
    members = np.tile(np.arange(5),len(left))
    def expanded(array, ids):
        return np.repeat(array[ids],5,axis=0)
    def day_path(ids,state,previous_zone,nstep):
        inputs, commands = expanded(exo,ids), expanded(zone,ids)
        trajectory = []
        for t in range(nstep):
            state = dyn.step(state,inputs[:,t],commands[:,t],previous_zone,members)
            previous_zone = commands[:,t]
            trajectory.append(state)
        return np.stack(trajectory,axis=1).reshape(len(ids),5,nstep,5)
    first = day_path(left,expanded(truth[:,0],left),expanded(zone[:,0],left),96)
    np.testing.assert_array_equal(first[:,:,:,0],expected)
    history = expanded(zone[:,-1],left)
    carry = day_path(right,first[:,:,-1].reshape(-1,5),history,95)
    reset = day_path(right,expanded(truth[:,0],right),history,95)
    assert np.isfinite(carry).all() and np.isfinite(reset).all()
    OUT.mkdir(exist_ok=True,parents=True)
    tmp = OUT/f"{period}_{fit}.part.npz"
    np.savez_compressed(tmp, first_day=days[left], day=days[right], digest=digest, fit=fit,
                        initial=first[:,:,-1], truth=truth[right], carry=carry, reset=reset)
    tmp.replace(OUT/f"{period}_{fit}.npz")
    print(fit,period,len(left),"pairs, first 96 NH4 steps match",flush=True)


def main(fit):
    _,_,daily,_ = base.T.base.world("raw")
    dates = periods()
    if fit==0:
        verify_inputs(daily, np.concatenate(list(dates.values())))
    dyn, digest = base.load_dynamics(daily,fit)
    for period in ("held","dev_raw"):
        simulate(fit,period,daily,dyn,digest,dates[period])


if __name__=="__main__":
    main(int(sys.argv[1]))
