"""Audit all recorded training iterations, selected policies and physical outcomes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from prices import HERE, MODES, STEPS, build, policy, metrics, CUTOFF
from check_history import physical
from all_prefixes import PROJECT, sources, reached


def check(root):
    bank = build(root)
    frame = bank.frame
    dates = pd.to_datetime(frame.day)
    cuts = dates.where(frame.stage.eq("fit"),pd.Timestamp(CUTOFF)).dt.to_period("W-SUN").dt.start_time
    keys = policy.KEY+policy.ID
    decisions = pd.read_csv(HERE/"decisions.csv").set_index(keys+["mode"])
    training = pd.read_csv(HERE/"training.csv").set_index(["cutoff","mode","step"])
    with np.load(HERE/"iterations.npz") as archive:
        for cut,r in frame.groupby(cuts).indices.items():
            date = str(cut.date())
            past = np.flatnonzero(frame.stage.eq("fit") & (dates+pd.Timedelta(days=1)<cut))
            ix = pd.MultiIndex.from_frame(frame.iloc[r][keys])
            assert (decisions.xs("group",level="mode").loc[ix,"cutoff"]==date).all()
            if dates.iloc[past[frame.active.to_numpy()[past]]].nunique()<2:
                for mode in (*MODES,"initial"):
                    assert (decisions.xs(mode,level="mode").loc[ix,"arm"]==0).all()
                continue
            rows = archive[date+"_rows"]
            np.testing.assert_array_equal(rows,np.union1d(past,r))
            for mode in MODES:
                ps = archive[date+"_"+mode+"_prices"]
                arms = archive[date+"_"+mode+"_arms"]
                expected = np.ones(ps.shape[1:])/np.prod(ps.shape[1:])
                best = []
                for step,arm in enumerate(arms):
                    np.testing.assert_allclose(ps[step],expected,atol=2e-12)
                    delta = bank.delta[past,arm[np.searchsorted(rows,past)]]
                    gaps = []
                    for _,g in sorted(frame.iloc[past].groupby(["seed","world"]).indices.items()):
                        observed = delta[g].mean(axis=0)
                        observed[:,0] *= 100/bank.base[past[g],:,0].mean(axis=0)
                        gaps.append((observed-policy.LIMIT)/policy.SCALE)
                    gaps = np.array(gaps)
                    entry = training.loc[date,mode,step]
                    vals = (max(0.,gaps.max()),gaps[...,0].max())
                    np.testing.assert_allclose(vals,[entry.violation,entry.worst_air],atol=1e-8)
                    best.append((*np.round(vals,10),step))
                    increment = gaps if mode=="group" else gaps.mean(axis=0)
                    expected = expected*np.exp(increment/2)
                    expected /= expected.sum()
                winner = min(best)[2]
                np.testing.assert_array_equal(training.loc[(date,mode)].query("chosen").index,[winner])
                np.testing.assert_array_equal(arms[winner,np.searchsorted(rows,r)],
                                              decisions.xs(mode,level="mode").loc[ix,"arm"])
                np.testing.assert_array_equal(arms[0,np.searchsorted(rows,r)],
                                              decisions.xs("initial",level="mode").loc[ix,"arm"])
    results = pd.read_csv(HERE/"metrics.csv").set_index(policy.KEY+["mode","control","end"])
    inputs = reached.logs()
    for key in inputs[0].groups:
        day,member,code,_,off,release,_ = sources(root,key,inputs)
        with np.load(root/PROJECT/f"s{key[0]}"/f"{key[1]}_{key[2]}.npz") as f:
            paths = np.stack((release,f["traces"]),axis=1).reshape(12,*off.shape)
        labels = pd.MultiIndex.from_arrays([*[np.repeat(k,len(day)) for k in key],day,member],names=keys)
        for mode in (*MODES,"initial"):
            log = decisions.xs(mode,level="mode").loc[labels].reset_index()
            for end in (95,120):
                cost = physical(paths,end)
                baseline = physical(off,end).mean(axis=0)
                random = np.zeros(4)
                for g in log.groupby(["day","branch"]).indices.values():
                    for a in log.arm.iloc[g]:
                        random += cost[a,g].mean(axis=0)/len(day)
                for control,out in (("policy",cost[log.arm,np.arange(len(day))].mean(axis=0)),("matched",random)):
                    delta = out-baseline
                    saving = -100*delta[0]/baseline[0]
                    record = results.loc[*key,mode,control,end]
                    np.testing.assert_allclose(record[["air","nh","do","mean_nh","saving"]].to_numpy(float),
                                               np.r_[delta,saving],atol=1e-7,rtol=0)
                    assert record.half==(saving>=.5-1e-9 and (delta[1:]<=policy.LIMIT[1:]+1e-9).all())
    print(f"Verified {len(training)} updates, {len(decisions)} deployed decisions and {len(results)} endpoints.")


if __name__=="__main__":
    check(Path(sys.argv[1]))
