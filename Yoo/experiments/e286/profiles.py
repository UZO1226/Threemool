"""Fit a categorical FCSRL head from finite, matched two-block airflow interventions."""
from pathlib import Path
import copy
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "e283"))
from feedback import HistoricalStudy, STAGES, WORLDS, park, publish, recovery_brake

# Integer thousandths preserve the existing scalar flow conversion and exact neutral action.
PROFILES = np.array([[1000, 1000], [950, 950], [1100, 800], [800, 1100]])
STARTS = tuple(range(0, 84, 12))
METHODS = ("soft_actor", "hard_actor", "soft_raw", "constant")


def rates(ids, step, profiles=PROFILES):
    if step >= 84:
        return np.full(len(ids), 1000)
    return profiles[ids, int(step % 12 >= 6)]


def physical_step(study, env, guard, scale):
    obs = env.obs()
    actor = study.agent.act_det(obs)[:, 0]
    proposal = actor.copy()
    for factor in np.unique(scale):
        if factor != 1000:
            mask = scale == factor
            proposal[mask] = park.choices.old.scale(actor[mask], int(factor))
    action, _ = guard(obs, proposal, env)
    _, _, _, _, info = env.step(action)
    return np.column_stack([info["air"], env.state[:, 0], env.state[:, 2:].max(axis=1)])


def water_and_air(trace):
    air, nh, oxygen = trace.transpose(2, 0, 1)
    return np.column_stack([.25 * air.sum(axis=1), 15 * (nh > 4.).sum(axis=1),
                            15 * (oxygen > 2.).sum(axis=1), nh.mean(axis=1)])


def target_distribution(outcomes):
    # Outcomes are volume, NH4 exceedance time, DO exceedance time, mean NH4.
    neutral = outcomes[:, :1]
    diff = outcomes - neutral
    volume = neutral[:, :, 0]
    saving = np.divide(-100 * diff[:, :, 0], volume, out=np.zeros(diff.shape[:2]), where=volume > 0)
    eligible = ((saving > 0) & (diff[:, :, 1] <= 0) & (diff[:, :, 2] <= 0) & (diff[:, :, 3] <= .05))
    eligible[:, 0] = True
    scores = np.where(eligible, saving / .5, -np.inf)
    weights = softmax(scores, axis=1)
    assert (weights[~eligible] == 0).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-13)
    return eligible, weights


def copy_env(env):
    branch = copy.copy(env)
    for key in ("state", "prev_air", "prev_zone"):
        setattr(branch, key, getattr(env, key).copy())
    return branch


@torch.no_grad()
def training_world(results, study, world):
    env = study.envs[world]
    episodes = park.choices.old.all_episodes(study.dates["fit"], 5)
    env.reset(episodes)
    neutral_guard = recovery_brake(study.forecast)
    data = {key: [] for key in ("day", "member", "world", "step", "obs", "hidden", "outcomes")}
    n = len(episodes)
    with np.load(results / "e281_flow_memory" / f"s{study.seed}/fit" / world / "baseline.npz") as base:
        np.testing.assert_array_equal(base["day"], [d for d, _ in episodes])
        np.testing.assert_array_equal(base["member"], env.member)
        reference = np.stack([base[k] for k in ("air", "nh4", "max_do")], axis=2)
    for start in STARTS:
        assert env.t == start
        obs = env.obs()
        window = min(24, env.T-start)
        outcomes = []
        for option, profile in enumerate(PROFILES):
            branch = copy_env(env)
            guard = recovery_brake(study.forecast)
            trace = []
            for offset in range(window):
                factor = profile[offset // 6] if offset < 12 else 1000
                trace.append(physical_step(study, branch, guard, np.full(n, factor)))
            trace = np.stack(trace, axis=1)
            if option == 0:
                np.testing.assert_array_equal(trace, reference[:, start:start+window])
            outcomes.append(water_and_air(trace))
        labels = dict(day=[d for d, _ in episodes], member=env.member.copy(), world=np.repeat(world,n),
                      step=np.full(n,start), obs=obs, hidden=study.head.hidden(obs), outcomes=np.stack(outcomes,axis=1))
        for key, value in labels.items():
            data[key].append(value)
        # Visit the next training state under the unmodified policy independently of all labels.
        for t in range(start, min(start+12, env.T)):
            physical = physical_step(study, env, neutral_guard, np.full(n,1000))
            np.testing.assert_array_equal(physical, reference[:,t])
    return {key: np.concatenate(value) for key, value in data.items()}


def features(data, method):
    if method == "constant":
        return np.empty((len(data["obs"]), 0))
    return np.asarray(data["obs" if method == "soft_raw" else "hidden"], dtype=float)


def fit_head(x, weights):
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.
    design = np.column_stack([(x - mu)/sd, np.ones(len(x))])
    n, width = design.shape
    classes = weights.shape[1]

    def objective(flat):
        matrix = flat.reshape(width, classes)
        logits = design @ matrix
        value = (logsumexp(logits,axis=1) - (weights*logits).sum(axis=1)).sum() + .5*(flat@flat)
        grad = design.T @ (softmax(logits,axis=1)-weights) + matrix
        return value/n, grad.ravel()/n

    result = minimize(objective,np.zeros(width*classes),jac=True,method="L-BFGS-B",
                      options={"maxiter":500, "gtol":1e-8, "ftol":1e-13})
    gradient = float(np.abs(result.jac).max())
    assert result.success and gradient <= 1e-5, (result.message, gradient)
    return dict(mu=mu, sd=sd, matrix=result.x.reshape(width,classes),
                iterations=result.nit, loss=result.fun, gradient=gradient)


def choose(head, x):
    normalized = (x-head["mu"])/head["sd"]
    return (normalized @ head["matrix"][:-1] + head["matrix"][-1]).argmax(axis=1)


def learn(results, study):
    gathered = []
    for world in WORLDS:
        path = study.out / f"training_{world}.npz"
        if not path.is_file():
            publish(path, **training_world(results, study, world))
        with np.load(path) as source:
            data = dict(source)
        assert len(data["day"]) == 420 and set(data["day"]) == set(study.dates["fit"])
        assert set(data["world"]) == {world}
        gathered.append(data)
    train = {key: np.concatenate([g[key] for g in gathered]) for key in gathered[0]}
    eligible, soft = target_distribution(train["outcomes"])
    hard = np.eye(len(PROFILES))[soft.argmax(axis=1)]
    heads = {}
    for method in METHODS:
        x = features(train,method)
        h = fit_head(x,hard if method == "hard_actor" else soft)
        publish(study.out/f"head_{method}.npz", **h)
        heads[method] = h
    publish(study.out/"targets.npz", eligible=eligible, soft=soft, hard=hard,
            day=train["day"], member=train["member"], world=train["world"], step=train["step"])
    return heads


@torch.no_grad()
def evaluate(study, env, episodes, method, head, limit=None, select_profile=None, *,
             observe_prefix=None, prefix_length=0, profiles=PROFILES):
    env.reset(episodes)
    guard = recovery_brake(study.forecast)
    decisions, trace, factors = [], [], []
    for t in range(env.T if limit is None else limit):
        if t < prefix_length:
            observe_prefix(env.obs(), t)
        if t in STARTS:
            obs = env.obs()
            if select_profile is not None:
                ids = select_profile(obs, t)
            elif method == "neutral":
                ids = np.zeros(len(obs), dtype=int)
            else:
                data = {"obs": obs}
                if method in ("soft_actor", "hard_actor"):
                    data["hidden"] = study.head.hidden(obs)
                x = features(data, method)
                ids = choose(head,x)
            decisions.append(ids)
        factor = rates(ids,t,profiles)
        factors.append(factor)
        trace.append(physical_step(study,env,guard,factor))
    air, nh4, oxygen = np.stack(trace, axis=1).transpose(2,0,1)
    return dict(day=np.array([d for d,_ in episodes]), member=env.member.copy(),
                profile=np.stack(decisions,axis=1), scale=np.stack(factors,axis=1), air=air, nh4=nh4, max_do=oxygen)
