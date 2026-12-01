"""Collect on-policy Gaussian score-function samples above the frozen FCSRL policy and Park shield."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e264"))
from head import HistoricalStudy, ROOT, WORLDS, measured_inputs, park

SIGMA = .05
PAIRS = 4


def publish(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def make_basis(study, out):
    path = out / "basis.npz"
    if not path.exists():
        splits, days = park.choices.folds.load_days(study.prep / "data.pkl")
        observations = measured_inputs(days, splits["train"][:84])
        hidden = study.head.hidden(observations)
        center = hidden.mean(axis=0)
        _, singular, rows = np.linalg.svd(hidden - center, full_matrices=False)
        sd = singular / np.sqrt(len(hidden) - 1)
        sign = np.sign(rows[np.arange(len(rows)), abs(rows).argmax(axis=1)])
        basis = rows * (sign / np.maximum(sd, .01*sd.max()))[:, None]
        z = (hidden-center) @ basis.T
        gram = z.T @ z / len(z)
        assert np.linalg.eigvalsh(gram).max() <= 1 + 1e-9
        publish(path, center=center, basis=basis, sd=sd, fit_days=splits["train"][:84])
    with np.load(path) as saved:
        return saved["center"], saved["basis"]


def returns(costs):
    return np.cumsum(costs[:, ::-1], axis=1)[:, ::-1]


def episode_gradients(features, noise, costs, baseline):
    advantage = returns(costs) - returns(baseline)
    return np.einsum("nt,ntf,ntc->ncf", noise / SIGMA, features, advantage, optimize=True)


@torch.no_grad()
def sample(study, world, episodes, noise, deterministic=False):
    env = study.envs[world]
    guard = park.brake(study.forecast)
    obs = env.reset(episodes)
    states, proposals, supplied, costs = [], [], [], []
    for t in range(noise.shape[1]):
        states.append(obs)
        norm = study.agent._t(study.agent.obs_normalizer(obs))
        mean = study.agent.dist(norm).mean.numpy().ravel()
        if deterministic:
            proposed = np.clip(mean, -1., 1.)
            np.testing.assert_array_equal(proposed, study.agent.act_det(obs).ravel())
        else:
            proposed = np.clip(mean + SIGMA * noise[:, t], -1., 1.)
        applied, _ = guard(obs, proposed, env)
        obs, _, _, _, info = env.step(applied)
        proposals.append(proposed)
        supplied.append(info["air"])
        costs.append(np.column_stack([.25 * info["air"], 15 * (env.state[:, 0] > 4),
                                      15 * (env.state[:, 2:].max(axis=1) > 2)]))
    return dict(observations=np.stack(states, axis=1), proposal=np.stack(proposals, axis=1),
                air=np.stack(supplied, axis=1), costs=np.stack(costs, axis=1),
                day=np.array([d for d, _ in episodes]), member=np.array([m for _, m in episodes]), noise=noise)


def features_from(study, obs, center, basis):
    hidden = study.head.hidden(obs.reshape(-1, obs.shape[-1]))
    scaled = (hidden - center) @ basis.T
    return np.column_stack([np.ones(len(hidden)), scaled]).reshape(*obs.shape[:2], -1)


def collect(seed, target, probe=False):
    out = target / f"s{seed}"
    out.mkdir(exist_ok=True, parents=True)
    with (out/".sample.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        study = HistoricalStudy(seed, target)
        center, basis = make_basis(study, out)
        episodes = list(park.choices.old.all_episodes(study.dates["fit"], 5))
        rng = np.random.default_rng(272000 + seed)
        noises = rng.normal(size=(PAIRS, len(episodes), 95))
        for world in WORLDS:
            file = out / f"{world}_baseline.npz"
            if probe:
                base = sample(study, world, episodes, np.zeros((len(episodes), 3)), deterministic=True)
                eps = noises[0, :, :3]
                both = sample(study, world, episodes+episodes, np.concatenate([eps,-eps]))
                n = len(episodes)
                np.testing.assert_array_equal(both["observations"][:n, 0], base["observations"][:, 0])
                np.testing.assert_array_equal(both["observations"][n:, 0], base["observations"][:, 0])
                assert (both["proposal"][:n] != both["proposal"][n:]).any()
                assert (both["observations"][:n, 1:] != both["observations"][n:, 1:]).any()
                print(world, "independent closed-loop branches verified", flush=True)
                continue
            if not file.exists():
                base = sample(study, world, episodes, np.zeros((len(episodes), 95)), deterministic=True)
                total = np.add.accumulate(base["costs"], axis=1)[:, -1]
                original = ROOT / f"e264_head/s{seed}/fit" / world / ("_".join(float(0).hex() for _ in range(3))+".npz")
                with np.load(original) as f:
                    for k in ("day","member"):
                        np.testing.assert_array_equal(base[k], f[k])
                    np.testing.assert_array_equal(total, f["outcomes"])
                publish(file, **base)
            with np.load(file) as f:
                baseline = np.concatenate([f["costs"], f["costs"]])
            for i, eps in enumerate(noises):
                pair = out / f"{world}_pair{i}.npz"
                if pair.exists():
                    continue
                z = np.concatenate([eps, -eps])
                rows = sample(study, world, episodes+episodes, z)
                features = features_from(study, rows["observations"], center, basis)
                grad = episode_gradients(features, z, rows["costs"], baseline)
                assert np.isfinite(grad).all()
                publish(pair, **rows, gradient=grad)
                print(seed, world, "pair", i+1, "/", PAIRS, flush=True)


def toy():
    points, weights = np.polynomial.hermite.hermgauss(6)
    noise = np.sqrt(2.) * points
    weights = weights / np.sqrt(np.pi)
    mean, feature = .7, np.array([1., -2.])
    cost = (mean + SIGMA*noise)**2
    x = np.broadcast_to(feature, (len(noise), 1, 2))
    gradients = episode_gradients(x, noise[:, None], cost[:, None, None], np.full((len(noise),1,1),mean**2))
    np.testing.assert_allclose(weights @ gradients[:, 0], 2*mean*feature, atol=1e-12)
    np.testing.assert_array_equal(returns(np.array([[[2],[3],[4]]])).ravel(), [9,7,4])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("probe","collect"))
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=range(10,15))
    a = p.parse_args()
    toy()
    collect(a.seed, a.out, probe=a.task == "probe")
