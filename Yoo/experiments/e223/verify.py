"""Verify selected transitions, lookup limits and reported decisions from scratch."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from search import inputs, BINS, park


def check(root, packet, world, generations):
    dates, env, _ = inputs(root, world, exact=True)
    obj = pd.read_pickle(root / "e139/main/prefix108/prepared/data.pkl")
    train = pd.concat([obj["data"].loc[d] for d in obj["days"]["train"]])
    floor = train.air.groupby(np.digitize(train.nh4, BINS, right=True)).quantile(.05).to_numpy()
    episodes = [(day, m) for m in range(5) for day in dates]
    env.reset(episodes)
    out = root / "e223"
    with np.load(root / f"e217/early/{world}/record/record.npz") as ref:
        ix = {(d, int(m)):i for i, (d, m) in enumerate(zip(ref["day"], ref["member"]))}
        ref_ids = [ix[ep] for ep in episodes]
        historical = np.stack([ref[k][ref_ids] for k in ("air", "nh4", "max_do")], axis=-1)
    def unpack(key):
        values = []
        for m in range(5):
            with np.load(out / world / f"m{m}_g{generations}.npz") as z:
                np.testing.assert_array_equal(z["day"], dates)
                assert z["member"] == m
                values.append(z[key])
        return np.concatenate(values)
    np.testing.assert_allclose(unpack("record"), historical, rtol=0, atol=1e-9)
    actions, chosen = unpack("best"), unpack("chosen")
    assert np.all((actions >= .4) & (actions <= 1.5))
    for t in range(95):
        air = env.x["air"][:, t]
        lower = floor[np.digitize(env.state[:, 0].astype("float32"), BINS, right=True)]
        command = np.clip(np.maximum(air*actions[:, t//12], lower), 0, 9000)
        other = env.dyn.step(env.state, env.x["exo"][:, t], park.action_to_air(park.air_to_action(air))[:,None]*env.x["frac"][:,t], env.prev_zone, env.member)
        np.testing.assert_allclose(other[:, 0], chosen[:, t, 3], rtol=0, atol=1e-9)
        _, _, _, _, info = env.step(park.air_to_action(command))
        np.testing.assert_allclose(np.column_stack((info["air"], env.state[:,0], env.state[:,2:].max(1))), chosen[:,t,:3], rtol=0, atol=1e-9)
    for arm, op in (("down", np.minimum), ("up", np.maximum)):
        counter = unpack(arm)
        np.testing.assert_allclose(counter[...,0], op(chosen[...,0],historical[...,0]), rtol=0, atol=1e-8)
        env.reset(episodes)
        for t in range(95):
            env.step(park.air_to_action(counter[:,t,0]))
            np.testing.assert_allclose(env.state[:,0], counter[:,t,1], rtol=0, atol=1e-9)
            np.testing.assert_allclose(env.state[:,2:].max(1), counter[:,t,2], rtol=0, atol=1e-9)
    def water(a):
        return np.column_stack([a[...,1].mean(1), (a[...,1]>4).sum(1)*15, (a[...,2]>2).sum(1)*15])
    found = (water(chosen) <= water(historical) + [.05+1e-12,0,0]).all(1)
    np.testing.assert_array_equal(found, unpack("found"))
    savings = 100*(1-chosen[...,0].sum(1)/historical[...,0].sum(1))
    result = pd.read_csv(out / f"summary_g{generations}.csv").query("world==@world and arm=='chosen'").iloc[0]
    assert found.sum() == result.n
    np.testing.assert_allclose(savings[found].mean(), result.saving)
    pilot = pd.read_csv(packet / f"e222_oracle_{world}.csv").set_index("day")
    ids = [dates.index(d) for d in pilot.index]
    assert ids == list(range(0,34,3))
    base = np.column_stack((historical[...,0].sum(1)/4,water(historical)))
    np.testing.assert_allclose(base[ids],pilot[["air0","nh0","viol0","do0"]],rtol=0,atol=1e-8)
    print(world, "baseline across 170 episodes, pilot baseline on 12 and 64600 sklearn transitions verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("packet",type=Path)
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("generations",type=int)
    a=p.parse_args()
    check(a.root,a.packet,a.world,a.generations)
