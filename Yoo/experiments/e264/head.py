"""Adapt the last linear layer of a frozen aeration policy on historical simulated returns."""
import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e257"))
from delayed import ROOT, park
from grid_leaf import GridLeafTable

WORLDS = ("raw", "refit")
LIMIT = .05
TOL = 1e-7


def save_complete(table, path):
    temp = path.with_suffix(".tmp")
    table.to_csv(temp, index=False)
    temp.replace(path)


def measured_inputs(days, dates):
    batches = []
    for date in dates:
        record = days[date]
        exo = record["exo"][:-1]
        prior = np.r_[record["air"][0], record["air"][:-2]] / 9000
        batches.append(np.column_stack([record["state"][:-1], exo[:, 0] / 1000, exo[:, 1] / 10,
                                        exo[:, 2:4], exo[:, 4] / 50, prior]))
    return np.concatenate(batches).astype(np.float32)


class ActionHead:
    def __init__(self, agent, observations):
        self.agent = agent
        self.layer = agent.pi[-1]
        self.weight = self.layer.weight.detach().clone()
        self.bias = self.layer.bias.detach().clone()
        hidden = self.hidden(observations)
        self.center = hidden.mean(0)
        _, singular, vt = np.linalg.svd(hidden - self.center, full_matrices=False)
        std = singular[:2] / np.sqrt(len(hidden) - 1)
        assert std.min() > 1e-8
        directions = vt[:2]
        signs = np.sign(directions[np.arange(2), np.abs(directions).argmax(1)])
        self.basis = directions * (signs / std)[:, None]
        self.explained = singular[:2] ** 2 / (singular ** 2).sum()

    @torch.no_grad()
    def hidden(self, obs):
        norm = self.agent._t(self.agent.obs_normalizer(obs))
        return self.agent.pi[:-1](self.agent.policy_input(norm)).cpu().numpy().astype(float)

    @torch.no_grad()
    def set(self, theta):
        offset = LIMIT * np.asarray(theta[1:]) @ self.basis
        self.layer.weight.copy_(self.weight + torch.as_tensor(offset, dtype=self.weight.dtype))
        self.layer.bias.copy_(self.bias + LIMIT * theta[0] - float(offset @ self.center))

    def verify(self, observations):
        hidden = self.hidden(observations)
        with torch.no_grad():
            norm = self.agent._t(self.agent.obs_normalizer(observations))
            original = self.agent.dist(norm).mean.numpy().ravel().copy()
            theta = np.array([.25, -.40, .35])
            self.set(theta)
            actual = self.agent.dist(norm).mean.numpy().ravel()
            predicted = LIMIT * (theta[0] + (hidden - self.center) @ self.basis.T @ theta[1:])
            np.testing.assert_allclose(actual - original, predicted, atol=1e-6, rtol=1e-5)
            self.set(np.zeros(3))
            np.testing.assert_array_equal(self.agent.dist(norm).mean.numpy().ravel(), original)


def save_head(agent, checkpoint, theta, target):
    """Serialize the modified final layer with the identity of its frozen source files."""
    layer = agent.pi[-1]
    files = sorted(p for p in checkpoint.iterdir() if p.is_file())
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, weight=layer.weight.detach().cpu().numpy(), bias=layer.bias.detach().cpu().numpy(),
                 coordinates=theta, files=[p.name for p in files], sha256=[sha256(p.read_bytes()).hexdigest() for p in files])
    temp.replace(target)


@torch.no_grad()
def load_head(agent, checkpoint, filename):
    """Install an archived final layer in an agent already loaded from the matching checkpoint."""
    layer = agent.pi[-1]
    with np.load(filename) as stored:
        for name, expected in zip(stored["files"], stored["sha256"], strict=True):
            if sha256((checkpoint / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Source checkpoint mismatch for {name}")
        for parameter, name in ((layer.weight, "weight"), (layer.bias, "bias")):
            values = stored[name]
            assert values.shape == tuple(parameter.shape)
            parameter.copy_(torch.as_tensor(values, dtype=parameter.dtype, device=parameter.device))


def direction(gain, costs, constrained):
    # Positive and negative parts of each coordinate make the L1 bound linear.
    signed = np.column_stack([np.eye(3), -np.eye(3)])
    rows = [*[np.r_[-g @ signed, 1.] for g in gain], np.r_[np.ones(6), 0.]]
    bounds = [0., 0., 1.]
    if constrained:
        rows.extend(np.r_[c @ signed, 0.] for c in costs)
        bounds.extend([0.] * len(costs))
    answer = linprog(np.r_[np.zeros(6), -1.], A_ub=rows, b_ub=bounds,
                     bounds=[(0, 1)] * 6 + [(None, None)], method="highs")
    if not answer.success:
        raise RuntimeError(answer.message)
    theta = signed @ answer.x[:6] if -answer.fun > 1e-8 else np.zeros(3)
    assert np.abs(theta).sum() <= 1 + 1e-9
    assert not constrained or (costs @ theta).max() <= TOL
    np.testing.assert_allclose((gain @ theta).min(), -answer.fun, atol=TOL, rtol=0)
    return theta


class HistoricalStudy:
    def __init__(self, seed, out, head_type=ActionHead, record_nh4=False, record_check_nh4=False, record_fit_nh4=False):
        self.record_fit_nh4 = record_fit_nh4
        self.record_nh4 = record_nh4
        self.record_check_nh4 = record_check_nh4
        torch.set_num_threads(1)
        c = park.choices
        c.base.DeviceConfig().select_device(-1)
        folder = ROOT / "e139/main"
        self.prep = folder / "prefix108/prepared"
        splits, first = c.folds.load_days(self.prep / "data.pkl")
        later_split, later = c.folds.load_days(folder / "prefix148/prepared/data.pkl")
        train = splits["train"]
        assert len(train) == 108 and train[-1] < splits["val"][0] < later_split["val"][0]
        self.dates = {"fit": train[:84:7], "check": train[84::2],
                      "early": splits["val"], "late": later_split["val"]}
        assert len(self.dates["fit"]) == len(self.dates["check"]) == 12
        self.days = {**later, **first}
        self.seed = seed
        self.out = out / f"s{seed}"
        self.out.mkdir(exist_ok=True, parents=True)
        self.agent = c.trial.factory("fcsrl", seed, self.prep, c.base.common.config(66))
        self.checkpoint = folder / f"prefix108/fcsrl/seed_{seed}/model_final"
        self.agent.load(self.checkpoint)
        obs = measured_inputs(first, train[:84])
        self.head = head_type(self.agent, obs)
        self.check_observations = obs[::97]
        self.head.verify(self.check_observations)
        self.forecast = c.trial.fast.Dynamics(self.prep / "surrogate.pkl")
        for group in self.forecast.models:
            for i, model in enumerate(group):
                group[i] = GridLeafTable(park.LeafTable(model))
        self.plants = {world: c.trial.fast.FastDynamics(path) for world, path in zip(
            WORLDS, [self.prep / "surrogate.pkl", ROOT / "e198/prefix108/surrogate.pkl"])}
        self.envs = {w: c.trial.fast.BatchEnv(self.days, dyn) for w, dyn in self.plants.items()}

    def run_path(self, stage, vector, world):
        vector = np.where(vector == 0, 0., vector)
        # Exact hexadecimal coordinates distinguish all visited policy weights, including retries.
        return self.out / stage / world / ("_".join(float(x).hex() for x in vector) + ".npz")

    def check_nh4(self, theta):
        means = []
        for world in WORLDS:
            with np.load(self.run_path("check", np.asarray(theta), world)) as f:
                concentrations = f["nh4"]
                assert concentrations.shape == (60, 95)
                means.append(concentrations.mean())
        return np.asarray(means)

    def run(self, stage, theta, world, probe=False):
        vector = np.asarray(theta, dtype=float)
        vector = np.where(vector == 0, 0., vector)
        target = self.run_path(stage, vector, world)
        target.parent.mkdir(exist_ok=True, parents=True)
        env = self.envs[world]
        episodes = park.choices.old.all_episodes(self.dates[stage], 5)
        capture = not probe and ((self.record_fit_nh4 and stage == "fit")
                                 or (self.record_check_nh4 and stage == "check")
                                 or (self.record_nh4 and stage in ("early","late") and vector.any()))
        cached_outcomes = None
        if target.exists() and not probe:
            with np.load(target) as f:
                np.testing.assert_array_equal(f["theta"], vector)
                assert list(zip(f["day"], f["member"])) == list(episodes)
                if not capture or "nh4" in f:
                    return f["outcomes"]
                cached_outcomes = f["outcomes"]
        self.head.set(vector)
        guard = park.brake(self.forecast)
        obs = env.reset(episodes)
        outcomes = np.zeros((len(obs), 3))
        extra = {"nh4": np.empty((len(obs),env.T))} if capture else {}
        validate = stage in ("early", "late") and not vector.any()
        if validate:
            ref = (ROOT / "e201" / world / f"p108_s{self.seed}/shield_actor_1000.npz" if stage == "early"
                   else ROOT / "e260_cross/c108_p108" / world / f"s{self.seed}_1000.npz")
            with np.load(ref) as f:
                baseline = dict(f)
            assert list(zip(baseline["day"], baseline["member"])) == list(episodes)
        for t in range(3 if probe else env.T):
            actor = self.agent.act_det(obs)[:, 0]
            action, _ = guard(obs, actor, env)
            obs, _, _, _, info = env.step(action)
            if capture:
                extra["nh4"][:,t] = env.state[:,0]
            if validate:
                for key, values in (("proposed_air", park.action_to_air(actor)), ("air", info["air"]),
                                    ("nh4", env.state[:, 0]), ("max_do", env.state[:, 2:].max(1))):
                    np.testing.assert_array_equal(values, baseline[key][:, t])
            outcomes += np.column_stack([.25 * info["air"], 15 * (env.state[:, 0] > 4),
                                         15 * (env.state[:, 2:].max(1) > 2)])
        assert np.isfinite(outcomes).all()
        if capture:
            np.testing.assert_array_equal(15*(extra["nh4"]>4).sum(axis=1),outcomes[:,1])
        if cached_outcomes is not None:
            np.testing.assert_array_equal(cached_outcomes,outcomes)
        if not probe:
            tmp = target.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, theta=vector, day=np.array([d for d, _ in episodes]),
                                    member=env.member, outcomes=outcomes, **extra)
            tmp.replace(target)
            print(stage, self.seed, world, vector.round(4), flush=True)
        return outcomes

    def score(self, stage, theta):
        rows = [self.run(stage, theta, w) for w in WORLDS]
        if stage in ("early", "late"):
            days = self.dates[stage]
            episodes = park.choices.old.all_episodes(days, 5)
            mask = np.isin([d for d, _ in episodes], days[20:])
            assert mask.sum() == 100 and len(days) == 40
            rows = [r[mask] for r in rows]
        return np.stack([r.mean(axis=0) for r in rows])

    def learn(self):
        original = self.score("fit", np.zeros(3))
        estimates = []
        for unit in np.eye(3):
            estimates.append((self.score("fit", unit) - self.score("fit", -unit)) / 2)
        jac = np.stack(estimates, axis=-1)
        gains = -100 * jac[:, 0] / original[:, 0, None]
        checks = self.score("check", np.zeros(3))
        selected = []
        details = []
        for method in ("separate", "air_only"):
            theta = direction(gains, jac[:, 1:].reshape(4, 3), method == "separate")
            chosen = np.zeros(3)
            scales = (1., .5, .25) if theta.any() else ()
            for scale in scales:
                delta = self.score("check", scale * theta) - checks
                passed = (delta[:, 0] < 0).all() and (method == "air_only" or delta[:, 1:].max() <= TOL)
                for w, row in zip(WORLDS, delta):
                    details.append(dict(method=method, scale=scale, world=w, air=row[0], nh=row[1], do=row[2],
                                        accepted=passed))
                if passed:
                    chosen = scale * theta
                    break
            selected.append(dict(method=method, **dict(zip(("bias", "pc1", "pc2"), chosen)),
                                 **dict(zip(("initial_bias", "initial_pc1", "initial_pc2"), theta))))
        pd.DataFrame(details, columns=["method","scale","world","air","nh","do","accepted"]).to_csv(
            self.out / "backtracking.csv", index=False)
        np.savez(self.out / "fit.npz", jac=jac, base=original, basis=self.head.basis, center=self.head.center,
                 explained=self.head.explained, fit_days=self.dates["fit"], check_days=self.dates["check"])
        save_complete(pd.DataFrame(selected), self.out / "weights.csv")

    def evaluate(self):
        rows = []
        rules = pd.read_csv(self.out / "weights.csv", float_precision="round_trip")
        for stage in ("early", "late"):
            base = self.score(stage, np.zeros(3))
            for rule in rules.itertuples():
                delta = self.score(stage, [rule.bias, rule.pc1, rule.pc2]) - base
                gains = -100 * delta[:, 0] / base[:, 0]
                for w, gain, diff in zip(WORLDS, gains, delta):
                    rows.append(dict(seed=self.seed, period=stage, world=w, method=rule.method, saving_pct=gain,
                                     air=diff[0], nh=diff[1], do=diff[2], passed=gain >= .5 and max(diff[1:]) <= TOL))
        for rule in rules.itertuples():
            theta = np.array([rule.bias, rule.pc1, rule.pc2])
            self.head.set(theta)
            desired = self.agent.act_det(self.check_observations)
            target = self.out / f"{rule.method}_head.npz"
            save_head(self.agent, self.checkpoint, theta, target)
            self.head.set(np.zeros(3))
            load_head(self.agent, self.checkpoint, target)
            np.testing.assert_array_equal(self.agent.act_det(self.check_observations), desired)
        save_complete(pd.DataFrame(rows), self.out / "metrics.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("probe", "learn", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int, choices=range(10, 15))
    a = parser.parse_args()
    if a.task == "probe":
        study = HistoricalStudy(a.seed, a.out)
        g = np.array([[2., 1., 0.], [2., 1., 0.]])
        c = np.array([[1., 0., 0.]] * 4)
        np.testing.assert_allclose(direction(g, c, True), [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(direction(g, c, False), [1, 0, 0], atol=1e-9)
        for w in WORLDS:
            study.run("early", np.zeros(3), w, probe=True)
        print("Head identity, action changes, constrained direction and archived decisions verified.")
    else:
        folder = a.out / f"s{a.seed}"
        folder.mkdir(exist_ok=True, parents=True)
        complete = folder / ("weights.csv" if a.task == "learn" else "metrics.csv")
        with (folder / f".{a.task}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not complete.is_file():
                study = HistoricalStudy(a.seed, a.out)
                if a.task == "learn":
                    study.learn()
                else:
                    study.evaluate()
