"""Audit matched plant outcomes and mean ammonium for each deterministic one-deviation update."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e273.report import load_comparison
from e272.report import read_scores

ARMS = ("immediate","hour","remaining")


def checked_attempts(folder, mean_gradients=None):
    """Compare the frozen fit prediction with the measured change on the separate check dates."""
    attempts = pd.read_csv(folder/"backtracking.csv")
    rows = []
    for attempt in attempts.itertuples(index=False):
        root = folder/attempt.method
        idx = ("raw","refit").index(attempt.world)
        with np.load(root/"direction.npz") as f:
            saving = attempt.scale*f["predicted_gain"][idx]
            nh, do = attempt.scale*f["predicted_water"][2*idx:2*idx+2]
            if mean_gradients is not None:
                concentration = attempt.scale*(mean_gradients[idx] @ f["coefficient"])
        base = read_scores(root,"check",attempt.world,[0.,0.,0.])
        changed = read_scores(root,"check",attempt.world,[attempt.scale,0.,0.])
        delta = (changed-base).mean()
        np.testing.assert_allclose(delta, [attempt.air,attempt.nh,attempt.do], rtol=0, atol=1e-7)
        result = attempt._asdict()
        result.update(predicted_saving_pct=saving, observed_saving_pct=-100*delta.air/base.air.mean(),
                      predicted_nh_minutes=nh, predicted_do_minutes=do)
        if mean_gradients is not None:
            result["predicted_mean_nh4_change"] = concentration
        rows.append(result)
    if not rows:
        return attempts
    table = pd.DataFrame(rows)
    for _, pair in table.groupby(["seed","method","scale"]):
        assert len(pair)==2 and set(pair.world)=={"raw","refit"}
        accepted = (pair.air<0).all() and (pair[["nh","do"]].to_numpy()<=1e-7).all()
        if mean_gradients is not None:
            accepted = accepted and (pair.mean_nh4_change<=.05).all()
        assert (pair.accepted == accepted).all()
    return table


def read_run(root,period,world,scale):
    coords=(float(scale),0.,0.)
    name="_".join(v.hex() for v in coords)+".npz"
    with np.load(root/period/world/name) as f:
        np.testing.assert_array_equal(f["theta"],coords)
        return {k:f[k] for k in ("day","member","outcomes","nh4") if k in f}


def concentrations(results,seed,root,period,world,scale):
    baseline=(results/"e201"/world/f"p108_s{seed}/shield_actor_1000.npz" if period=="early"
              else results/"e260_cross/c108_p108"/world/f"s{seed}_1000.npz")
    zero=read_run(root,period,world,0.)
    selected=read_run(root,period,world,scale) if scale else zero
    with np.load(baseline) as f:
        for run in (zero,selected):
            for k in ("day","member"):
                np.testing.assert_array_equal(run[k],f[k])
        before=f["nh4"]
        totals=np.column_stack([np.add.accumulate(.25*f["air"],axis=1)[:,-1],
                                15*(before>4).sum(axis=1),15*(f["max_do"]>2).sum(axis=1)])
        np.testing.assert_array_equal(zero["outcomes"],totals)
    after=selected["nh4"] if scale else before
    assert before.shape==after.shape==(200,95)
    np.testing.assert_array_equal(15*(after>4).sum(axis=1),selected["outcomes"][:,1])
    assert len(np.unique(zero["day"]))==40
    rows=[]
    for day in np.unique(zero["day"])[20:]:
        pick=zero["day"]==day
        assert len(np.unique(zero["member"][pick]))==pick.sum()==5
        rows.append(dict(day=day,base=before[pick].mean(),policy=after[pick].mean(),
                         change=(after[pick]-before[pick]).mean()))
    return rows


def report(source,out,seed_only=None):
    metrics,rules,diagnostics,daily,checks,signal=[],[],[],[],[],[]
    replays=[]
    seeds=range(10,15) if seed_only is None else (seed_only,)
    for seed in seeds:
        roots,sel,scores=load_comparison(seed,source,out,ARMS)
        folder=out/f"s{seed}"
        replay=pd.read_csv(folder/"replay_states.csv")
        assert set(zip(replay.world,replay.stratum)) == {(w,i) for w in ("raw","refit") for i in range(4)}
        assert len(replay)==8 and (replay.seed==seed).all() and (replay.transitions==11400).all()
        for row in replay.itertuples():
            archive=folder/f"{row.world}_stratum{row.stratum}.npz"
            assert sha256(archive.read_bytes()).hexdigest()==row.sha256
        replays.append(replay)
        checks.append(checked_attempts(folder))
        counts=pd.read_csv(folder/"diagnostics.csv")
        diagnostics.append(counts)
        with np.load(folder/"fit.npz") as f:
            slopes,air=f["slopes"],f["air"]
            np.testing.assert_array_equal(f["methods"],ARMS)
        for j,name in enumerate(ARMS):
            root=roots[name]
            mean=slopes[:,:,j].sum(axis=1)
            for wi,world in enumerate(("raw","refit")):
                by_time=counts[(counts.world==world)&(counts.method==name)].sort_values("stratum")
                np.testing.assert_array_equal(by_time.stratum,range(4))
                for cost,col in ((1,"different_nh"),(2,"different_do")):
                    zero=by_time[col].to_numpy()==0
                    assert not slopes[wi,zero,j,cost].any()
                signal.append(dict(seed=seed,method=name,world=world,pairs=by_time.branches.sum(),
                                   nh_pairs=by_time.different_nh.sum(),do_pairs=by_time.different_do.sum(),
                                   nh_gradient_present=bool(mean[wi,1].any()),do_gradient_present=bool(mean[wi,2].any())))
            with np.load(root/"direction.npz") as f:
                coef=f["coefficient"]
                gain=-100*(mean[:,0] @ coef)/air
                np.testing.assert_allclose(gain,f["predicted_gain"],atol=1e-7)
                np.testing.assert_allclose(mean[:,1:].reshape(4,-1) @ coef,f["predicted_water"],atol=1e-7)
                np.testing.assert_allclose(gain.min(),f["dual_bound"],atol=1e-7)
                if not mean[:,1:].any():
                    # With all four threshold gradients zero, the closest point on the line
                    # between the two air gradients gives the exact air-only solution.
                    g=-100*mean[:,0]/air[:,None]
                    line=g[0]-g[1]
                    mix=np.clip(-(g[1]@line)/(line@line),0,1) if line.any() else 0.
                    closest=g[1]+mix*line
                    norm=np.linalg.norm(closest)
                    expected=.05*closest/norm if .05*norm>1e-8 else np.zeros_like(closest)
                    np.testing.assert_allclose(coef,expected,rtol=1e-7,atol=1e-9)
            scale=sel.set_index("method").loc[name,"scale"]
            for period in ("early","late"):
                for world in ("raw","refit"):
                    for row in concentrations(source.parent,seed,root,period,world,scale):
                        daily.append(dict(seed=seed,method=name,period=period,world=world,**row))
        rules.append(sel)
        metrics.append(scores)
    m=pd.concat(metrics)
    v=m.groupby(["seed","method"]).passed.all().unstack()
    for control in ("immediate","hour"):
        v[f"only_vs_{control}"]=v.remaining & ~v[control]
        v[f"{control}_only"]=v[control] & ~v.remaining
    days=pd.DataFrame(daily)
    assert len(days)==len(seeds)*3*4*20
    summary=days.groupby(["seed","method","period","world"])[["base","policy","change"]].mean().reset_index()
    summary["within_005"]=summary.change<=.05
    if seed_only is None:
        for name,table in (("metrics",m),("selection",pd.concat(rules)),("diagnostics",pd.concat(diagnostics)),
                           ("daily_nh4",days),("mean_nh4",summary),("backtracking",pd.concat(checks)),
                           ("threshold_signal",pd.DataFrame(signal)),("replay_states",pd.concat(replays)),("verdict",v.reset_index())):
            table.to_csv(out/f"{name}.csv",index=False)
    print(v)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15),help="Verify one completed seed without publishing aggregate tables")
    a=p.parse_args()
    report(a.source,a.out,a.seed)
