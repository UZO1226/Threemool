"""Recover the selected flow from the guarded proposals and integrate the physical outcomes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e466"))
import assign

GAINS = {"full": (1.,1.), "half_cut": (.5,1.), "half_raise": (1.,.5), "half_both": (.5,.5)}


def inspect(trace, audit, original, code, mask, gains):
    assert np.isfinite(trace).all()
    base, goal, checked = audit.transpose(2,0,1)
    start = np.where(code>0, 12+6*((code-1)//3), 120)
    slot = np.arange(120)[None,:]-start[:,None]-2
    active = slot >= -2
    window = (slot>=0)&(slot<4)
    high = (mask[:,None] & (1<<np.clip(slot,0,3))) != 0
    gain = np.where(window, np.where(high, gains[1], gains[0]), 1.)
    before = slot < 0
    np.testing.assert_array_equal(trace[before], original[before])
    assert np.isfinite(audit[active]).all() and np.isnan(audit[~active]).all()
    delta = checked-base
    limit = np.clip(goal-base,-450.,450.)
    # Reconstruct the admissible volume interval after interpolation.
    wanted = base+limit
    target = np.where(gain == 1., wanted, base+gain*(wanted-base))
    admissible = ((delta>0) & (checked<=target)) | ((delta<0) & (checked>=target))
    permitted = ((slot==-2) & (delta<0)) | (window & np.where(high,delta>0,delta<0))
    actual = np.where(admissible & permitted, checked, base)
    np.testing.assert_array_equal(trace[:,:,0][active], actual[active])
    different = (trace != original).any(axis=2)
    changed = np.flatnonzero(different.any(axis=1))
    first = different[changed].argmax(axis=1)
    assert window[changed,first].all() and (gain[changed, first] < 1).all()
    assert (trace[changed,first,0] != original[changed,first,0]).all()
    if gains == (1.,1.):
        np.testing.assert_array_equal(trace, original)
    delivered = trace[:,:,0]-base
    # Pair with the full-strength rollout on exactly the same route.
    volume = .25 * (trace[:,:,0] - original[:,:,0])
    t = np.arange(120)[None,:]
    pulse_day = np.where(window & (t < 95),volume,0.).sum(1)
    pulse_night = np.where(window & (t >= 95),volume,0.).sum(1)
    post_day = np.where((slot >= 4) & (t < 95),volume,0.).sum(1)
    post_night = np.where((slot >= 4) & (t >= 95),volume,0.).sum(1)
    np.testing.assert_allclose(pulse_day+post_day,volume[:,:95].sum(1),rtol=0,atol=1e-7)
    np.testing.assert_allclose(pulse_day+pulse_night+post_day+post_night,volume.sum(1),rtol=0,atol=1e-7)
    return dict(pulse_day_m3=pulse_day.mean(), pulse_night_m3=pulse_night.mean(),
                post_day_m3=post_day.mean(), post_night_m3=post_night.mean(),
                day_vs_full_m3=volume[:,:95].sum(1).mean(), carry_vs_full_m3=volume.sum(1).mean(),
                changed_paths=len(changed), cuts=int(((delivered<0)&window).sum()),
                raises=int(((delivered>0)&window).sum()),
                cut_volume=float(-np.minimum(delivered[window],0).sum()*.25),
                raise_volume=float(np.maximum(delivered[window],0).sum()*.25))


def report(root, *, output=HERE, parent_report=HERE.parent/"e473", parent_project="e473_daily_inflow_policy",
           project="e475_directional_pi_magnitude"):
    reference = pd.read_csv(parent_report/"metrics.csv").query("method=='change'").set_index(
        ["seed","stage","world","endpoint"])
    results, activity, hashes = [], [], []
    for seed in range(10,15):
        for stage in assign.STAGES:
            for world in assign.WORLDS:
                folder = f"s{seed}"
                name = f"{stage}_{world}"
                with np.load(root/parent_project/folder/f"{name}_change.npz") as old, np.load(
                        root/"e325_overnight"/folder/stage/world/"neutral.npz") as off:
                    original = old["trace"]
                    neutral = np.stack([off[k] for k in ("air","nh4","max_do")],axis=-1)
                    for method, gains in GAINS.items():
                        path = root/project/folder/f"{name}_{method}.npz"
                        ctx = dict(seed=seed,stage=stage,world=world,method=method)
                        with np.load(path) as new:
                            for k in ("day","member","mask"):
                                np.testing.assert_array_equal(old[k],new[k])
                                if k!="mask":
                                    np.testing.assert_array_equal(off[k],new[k])
                            trace = new["trace"]
                            activity.append(dict(**ctx,**inspect(trace,new["audit"],original,new["code"],new["mask"],gains)))
                        hashes.append(assign.hashlib.sha256(path.read_bytes()).hexdigest()+"  "+folder+"/"+path.name)
                        for end,length in (("day",95),("carry",120)):
                            base = assign.raw.measures(neutral[:,:length]).mean(0)
                            diff = assign.raw.measures(trace[:,:length]).mean(0)-base
                            saving = -100*diff[0]/base[0]
                            safe = (diff[1:] <= np.array([0,0,.05])+1e-9).all()
                            results.append(dict(**ctx,endpoint=end,safe=safe,half=safe and saving>=.5-1e-9,
                                                **dict(zip(assign.VALUES,(saving,*diff)))))
                            if method=="full":
                                anchor = reference.loc[seed,stage,world,end]
                                np.testing.assert_allclose([saving,*diff],anchor[list(assign.VALUES)].to_numpy(float),atol=1e-8,rtol=0)
    table = pd.DataFrame(results)
    table.to_csv(output/"metrics.csv",index=False)
    pd.DataFrame(activity).to_csv(output/"activity.csv",index=False)
    table.groupby(["seed","method","stage"]).half.all().unstack().to_csv(output/"by_seed.csv")
    (output/"trajectories.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    report(p.parse_args().root)
