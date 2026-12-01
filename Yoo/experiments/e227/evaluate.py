"""Audit the decision tree and score closed-loop plans against two baselines."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from paths import FACTORS, TOL, f
from shared_schedule import metrics


def walk(masks, allowed):
    code = 0
    for row in masks:
        feasible = row[code]
        code = 4*code + next(i for i in allowed if feasible[i])
    return code


def chosen(z, baseline):
    n = len(z["member"])
    layers = [[] for _ in range(n)]
    ep, code = np.arange(n), np.zeros(n, dtype=int)
    for k in range(6):
        np.testing.assert_array_equal(z[f"episode{k}"], ep)
        np.testing.assert_array_equal(z[f"code{k}"], code)
        safe = z[f"safe{k}"]
        assert safe.shape == (len(ep), 4) and safe[:,3].all()
        for i, layer in enumerate(layers):
            idx = np.flatnonzero(ep == i)
            layer.append(dict(zip(code[idx], safe[idx])))
            neutral = 4**k-1
            np.testing.assert_array_equal(layer[-1][neutral][1], baseline[k,i])
        parent, action = np.nonzero(safe)
        ep, code = ep[parent], code[parent]*4 + action
    np.testing.assert_array_equal(z["episode"], ep)
    np.testing.assert_array_equal(z["code"], code)
    costs = z["metrics"]
    assert np.isfinite(costs).all()
    rows = []
    for i, layer in enumerate(layers):
        idx = np.flatnonzero(ep == i)
        lookup = dict(zip(code[idx], idx))
        assert len(lookup) == len(idx)
        best = idx[costs[idx,0].argmin()]
        choices = dict(neutral=4**6-1, single=walk(layer, (1,3)),
                       greedy=walk(layer, range(4)), upper=code[best])
        for arm, route in choices.items():
            j = lookup[route]
            assert costs[j,0] >= costs[best,0]
            rows.append((i, arm, route, len(idx), *costs[j]))
    return pd.DataFrame(rows, columns=["episode","arm","route","leaves","air","nh","nhmin","domin"])


def native(root, env, floor, df, z):
    """Replay selected full days with the nonaccelerated sklearn model."""
    model = joblib.load(root/"e225/feedback.joblib")
    keys = list(zip(df.day,df.member))
    env.reset(keys)
    route = df.route.to_numpy()
    ab = np.stack([FACTORS[route//(4**k)%4] for k in reversed(range(6))], axis=1)
    trace = []
    for t in range(95):
        if t in (0,36):
            k = t//12
            # Independent branch calculation from a replayed state, literal loop over actions.
            i = int((ab[:,:k+1] < 1).sum(axis=1).argmax())
            e = int(df.episode.iloc[i])
            prefix = route[i]//(4**(6-k))
            hit = np.flatnonzero((z[f"episode{k}"] == e) & (z[f"code{k}"] == prefix)).item()
            all_scores = []
            for scale in FACTORS:
                s = np.tile(env.state[i], (5,1))
                prev = np.tile(env.prev_zone[i], (5,1))
                hist = []
                for j in range(t,t+24):
                    ex = np.tile(env.x["exo"][i,j], (5,1))
                    cmd = f.command(model, s, ex, scale if j < t+12 else 1., floor)
                    zone = f.park.action_to_air(f.park.air_to_action(cmd))[:,None]*env.x["frac"][i,j]
                    s = env.dyn.step(s, ex, zone, prev, np.arange(5))
                    hist.append((s[:,0].copy(), s[:,2:].max(1)))
                    prev = zone
                h = np.asarray(hist)
                all_scores.append(np.stack([h[:,0].mean(0),15*(h[:,0]>4).sum(0),15*(h[:,1]>2).sum(0)], axis=-1))
            a = np.array(all_scores)
            np.testing.assert_array_equal((a-a[-1] <= TOL).all(axis=(1,2)), z[f"safe{k}"][hit])
        cmd = f.command(model, env.state, env.x["exo"][:,t], ab[:,t//12] if t<72 else 1., floor)
        _, _, _, done, info = env.step(f.park.air_to_action(cmd))
        trace.append(np.c_[info["air"], env.state[:,0], env.state[:,2:].max(1)])
    assert done
    np.testing.assert_allclose(metrics(np.stack(trace,axis=1)), df[["air","nh","nhmin","domin"]], atol=1e-7, rtol=0)


def score(root, world):
    dates, env, floor = f.inputs(root,world,exact=True)
    output = root/"e227"/world
    tables = []
    for shard in (0,1):
        with np.load(root/f"e226/{world}/base{shard}.npz") as prev:
            values = prev["values"]
            baseline = (values[:,:,:,1]-values[:,:,:,0] <= TOL).all(axis=(-1,-2))
            old = metrics(prev["trace"])
        with np.load(output/f"tree{shard}.npz") as z:
            df = chosen(z, baseline)
            expected = [(d,m) for d in dates[shard::2] for m in range(5)]
            assert expected == list(zip(z["day"],z["member"]))
            df["day"], df["member"] = z["day"][df.episode], z["member"][df.episode]
            native(root, env, floor, df, z)
            cols = ["air","nh","nhmin","domin"]
            np.testing.assert_allclose(df[df.arm=="neutral"][cols],old,rtol=0,atol=1e-7)
            for arm in ("fixed95","fixed90","pair"):
                with np.load(root/f"e225/{world}/{arm}_{shard}.npz") as other:
                    assert expected == list(zip(other["day"],other["member"]))
                    comp = pd.DataFrame(metrics(other["trace"]),columns=cols)
                    comp["arm"], comp["day"], comp["member"] = arm, other["day"], other["member"]
                    tables.append(comp)
            tables.append(df)
    table = pd.concat(tables,ignore_index=True)
    with np.load(root/f"e217/early/{world}/record/record.npz") as record:
        rec = pd.DataFrame(metrics(np.stack([record[n] for n in ("air","nh4","max_do")],axis=-1)),columns=cols)
        rec["day"],rec["member"]=record["day"],record["member"]
    rec = rec.set_index(["day","member"])
    table = table.set_index(["day","member"]).sort_index()
    neutral = table[table.arm=="neutral"]
    rows=[]; pieces=[]
    rng=np.random.default_rng(227)
    block=((rng.integers(0,34,(5000,5,1))+np.arange(7))%34).reshape(5000,35)[:,:34]
    for name, ref in (("feedback",neutral),("record",rec)):
        for arm, curve in table.groupby("arm"):
            base = ref.loc[curve.index,cols]
            assert len(curve)==170
            delta=curve[cols]-base
            ratio=100*(1-curve.air/base.air)
            daily=ratio.groupby(level="day").mean()
            water=delta[cols[1:]].groupby(level="member").mean()
            ok=(water<=TOL).all(axis=1)
            limits=np.quantile(daily.to_numpy()[block].mean(axis=1),[.025,.975])
            rows.append(dict(world=world,reference=name,arm=arm,saving=ratio.mean(),
                             volume_saving=100*(1-curve.air.sum()/base.air.sum()),lo=limits[0],hi=limits[1],
                             period_members=ok.sum(),days=(delta[cols[1:]]<=TOL).all(axis=1).groupby(level="day").all().sum(),
                             nh=water.nh.mean(),nhmin=water.nhmin.mean(),domin=water.domin.mean()))
            pieces.append(water.assign(saving=ratio.groupby(level="member").mean(),passed=ok,
                                       reference=name,arm=arm,world=world).reset_index())
    table.to_csv(output/"paths.csv")
    pd.concat(pieces).to_csv(output/"members.csv",index=False)
    summary=pd.DataFrame(rows)
    summary.to_csv(output/"summary.csv",index=False)
    print(summary.round(4).to_string(index=False))
    print("Audited all admissibility masks on neutral paths, all child IDs and leaf minima,",
          "64,600 native selected transitions and 1,920 sampled branch transitions.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("world",choices=("raw","refit"))
    a=parser.parse_args()
    score(a.root,a.world)
