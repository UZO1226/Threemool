"""Check fit-state constraints, commands, independent simulator trajectories and comparisons."""
import itertools
import json
import numpy as np
import pandas as pd
import torch
from controls import ARMS, HERE, OUT, SOURCE, old


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    train = json.loads((HERE.parent / "e30/data_manifest.json").read_text())["splits"]["train"]
    days = (train[148:161] + train[168:188])[16:]
    ep = list(itertools.product(days, range(5)))
    _, records = old.load_development(None)
    envs = {w: old.HistoryEnv({d: records[d] for d in days}, old.fast.Dynamics(p / "surrogate.pkl"))
            for w, p in old.WORLDS.items()}
    levels = pd.read_csv(OUT / "levels.csv").set_index(["seed", "world", "arm"])
    scores = pd.read_csv(OUT / "scores.csv").set_index(["seed", "world"])
    geometry = pd.read_csv(OUT / "geometry.csv").set_index(["seed", "arm"])
    assert (len(levels), len(scores), len(geometry)) == (160, 16, 72)
    for seed in range(8):
        agent = old.load("full", seed)
        with np.load(SOURCE / f"update_{seed}.npz") as ref, np.load(OUT / f"update_{seed}.npz") as z:
            steps = z["steps"]
            a, p = ref["steps"][1:3]
            np.testing.assert_equal(steps[0], p)
            np.testing.assert_allclose(steps[1:5] + steps[5:], np.tile(2*z["center"], (4, 1)), atol=1e-11)
            np.testing.assert_equal(z["signs"][:4], -z["signs"][4:])
            pred = steps @ ref["half"].mean(0).T
            np.testing.assert_allclose(pred[:, 0], pred[0, 0], atol=1e-8, rtol=0)
            gram = ref["gram"]
            centered = steps-z["center"]
            shares = ((centered @ gram)*centered).sum(1)/(p @ gram @ p)
            np.testing.assert_allclose(shares, z["share"], atol=1e-10)
        all_steps = np.vstack([a, steps])
        dot = np.zeros((10, 10))
        n = 0
        for group in range(4):
            with np.load(SOURCE / f"group_{group}/fit_{seed}.npz") as ref:
                observations = ref["obs"].reshape(-1, 13)
            for batch in np.array_split(observations, 20):
                x = agent._t(agent.obs_normalizer(batch))
                h = agent.pi[:-1](agent.policy_input(x)).numpy()
                change = h @ all_steps[:, :-1].T + all_steps[:, -1]
                dot += change.T @ change
                n += len(x)
        dot /= n
        np.testing.assert_allclose(dot.diagonal()[1:], .02**2, atol=1e-10)
        np.testing.assert_allclose(dot[0, 1:], dot[0, 1], atol=1e-10)
        distances = np.sqrt(np.maximum(0, dot[1, 1]+dot.diagonal()[1:]-2*dot[1, 1:]))
        for i, arm in enumerate(ARMS):
            np.testing.assert_allclose(geometry.loc[seed, arm], [shares[i], distances[i], *pred[i]], atol=1e-8)
        for world, env in envs.items():
            with np.load(OUT / f"{world}_{seed}.npz") as z:
                assert list(zip(z["day"], z["member"])) == ep and tuple(z["arms"]) == ARMS
                v = z["values"]
            assert v.shape == (9, 85, 95, 3) and np.isfinite(v).all()
            with np.load(SOURCE / f"{world}_{seed}.npz") as z:
                np.testing.assert_equal(v[0], z["values"][2])
                original = z["values"][0]
            if seed == 2:
                np.testing.assert_equal(v, np.repeat(v[:1], 9, axis=0))
            sample = v[:, [0, -1]].reshape(18, 95, 3)
            obs = env.reset([ep[0], ep[-1]]*9)
            params = np.repeat(steps, 2, axis=0)
            for t in range(95):
                x = agent._t(agent.obs_normalizer(obs))
                base = agent.dist(x).mean.numpy().ravel()
                h = agent.pi[:-1](agent.policy_input(x)).numpy()
                command = 4500*(1+(base+(h*params[:, :-1]).sum(1)+params[:, -1]).clip(-1, 1))
                np.testing.assert_allclose(sample[:, t, 0], command, atol=.06, rtol=0)
                obs, _, _, done, _ = env.step(sample[:, t, 0]/4500-1)
                np.testing.assert_allclose(env.state[:, 0], sample[:, t, 1], atol=1e-8, rtol=0)
                np.testing.assert_allclose(env.state[:, 2:].max(1), sample[:, t, 2], atol=1e-8, rtol=0)
            assert done
            rows = []
            for arm, raw in zip((*ARMS, "original"), [*v, original]):
                rows.append([raw[..., 0].mean()*23.75, (raw[..., 1] > 4).sum()/85*15, (raw[..., 2] > 2).sum()/85*15])
                np.testing.assert_allclose(levels.loc[seed, world, arm], rows[-1], atol=1e-8)
            m = np.asarray(rows)
            diff = m[0] - m[1:9].mean(axis=0)
            # Violation times lie on a discrete 15/85-minute grid per policy.
            row = scores.loc[seed, world]
            np.testing.assert_allclose(row.iloc[:3].astype(float), diff, atol=1e-8)
            assert list(row.iloc[3:]) == [sum(m[0,1]<m[1:9,1]), sum(m[0,1]==m[1:9,1]), diff[1]<-1e-9,
                                         diff[1]<-1e-9 and max(diff[0], diff[2])<=1e-9,
                                         m[0,0]<=.99*m[-1,0] and max(m[0,1:]-m[-1,1:])<=0]
        print("verified seed", seed, flush=True)
    print("Verified 16 evaluation files, 12240 policy episodes, 288 sklearn trajectory replays and all table entries.")


if __name__ == "__main__":
    verify()
