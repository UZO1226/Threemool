"""Locate the first recovery transition that spends an episode's initial air savings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EPS = 1e-6


def dominant(actor, shield):
    if abs(actor-shield) <= EPS:
        return "tie"
    return "actor" if actor > shield else "shield"


def onset_order(actor, shield):
    times = [np.flatnonzero(v > EPS) for v in (actor,shield)]
    if not len(times[0]):
        return "shield_only" if len(times[1]) else "neither"
    if not len(times[1]):
        return "actor_only"
    a,b = (x[0] for x in times)
    return "same" if a == b else ("actor_first" if a < b else "shield_first")


def cell(root, seed, stage, world):
    path = Path(f"s{seed}") / stage / world
    cmd = root / "e333_command_balance" / path
    env = root / "e325_overnight" / path
    with np.load(cmd/"original.npz") as l, np.load(cmd/"neutral.npz") as n, \
            np.load(env/"interleaved.npz") as f, np.load(env/"neutral.npz") as b:
        day, member, codes = (f[k] for k in ("day","member","code"))
        for g in (l,n,b):
            for k in ("day","member"):
                np.testing.assert_array_equal(g[k],f[k])
        np.testing.assert_array_equal(l["code"],codes)
        live, baseline = l["commands"],n["commands"]
        np.testing.assert_array_equal(live[:,:,2],f["air"])
        np.testing.assert_array_equal(baseline[:,:,2],b["air"])
        nh = f["nh4"].astype(np.float32)
    delta = .25*(live-baseline)
    net = delta[:,:,2]
    cumulative = net.cumsum(axis=1)
    np.testing.assert_allclose(cumulative[:,-1], .25*(live[:,:,2].sum(axis=1)-baseline[:,:,2].sum(axis=1)),atol=1e-8,rtol=0)
    rows = []
    for i,code in enumerate(codes):
        if not code:
            np.testing.assert_array_equal(net[i],0.)
            continue
        end = 6*((int(code)-1)//3)+12
        actor = delta[i,end:,0]
        shield = .25*((live[i,end:,2]-live[i,end:,1])-(baseline[i,end:,2]-baseline[i,end:,1]))
        np.testing.assert_array_equal(delta[i,end:,1],actor)
        np.testing.assert_allclose(actor+shield,net[i,end:],atol=1e-9,rtol=0)
        saved = -cumulative[i,end-1]
        row = dict(seed=seed,stage=stage,world=world,day=day[i],member=int(member[i]),end=end,
                   initial_saving=saved,final_saving=-cumulative[i,-1],eligible=saved>EPS,crossed=False)
        spend = np.flatnonzero(cumulative[i,end:] >= 0.)
        if saved>EPS and len(spend):
            j = int(spend[0])
            t = end+j
            assert cumulative[i,t-1] < 0 and net[i,t] > 0
            a,b = actor[:j+1].sum(),shield[:j+1].sum()
            np.testing.assert_allclose(a+b-saved,cumulative[i,t],atol=1e-8,rtol=0)
            row.update(crossed=True,step=t,minutes_after_end=15*(j+1),
                       local=dominant(actor[j],shield[j]),accumulated=dominant(a,b),
                       order=onset_order(actor[:j+1],shield[:j+1]),actor_m3=actor[j],shield_m3=shield[j],
                       recovered=cumulative[i,-1]<0.,rise=live[i,t,0]>live[i,t-1,2]+EPS,
                       stable_nh=nh[i,t-1]<4. and nh[i,t-1]<=nh[i,t-2])
        rows.append(row)
    return rows


def run(root):
    rows = [r for s in range(10,15) for stage in ("fit","check") for w in ("raw","refit") for r in cell(root,s,stage,w)]
    all_rows = pd.DataFrame(rows)
    folder=root/"e357_savings_crossings"
    folder.mkdir(parents=True,exist_ok=True)
    all_rows.to_csv(folder/"events.csv",index=False)
    cross = all_rows[all_rows.crossed].copy()
    cross["observable"] = cross.rise & cross.stable_nh
    counts=all_rows.groupby(["seed","stage","world"]).agg(active=("crossed","size"),eligible=("eligible","sum"),
                                                        crossed=("crossed","sum"))
    counts.to_csv(HERE/"counts.csv")
    patterns=cross.groupby(["local","accumulated","order","recovered","observable"]).size().rename("episodes")
    patterns.to_csv(HERE/"patterns.csv")
    print(counts.sum())
    for column in ("local", "accumulated", "order", "recovered", "observable"):
        print(column, cross[column].value_counts().to_dict())
    print(cross.groupby("recovered").observable.agg(["size","sum"]))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
