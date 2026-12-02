"""Learn action-outcome differences without using the scored member in fitting."""
from copy import deepcopy
import sys

import numpy as np
import torch
from torch import nn

from data import OUT, load, p
from fcsrl.network.representation import Encoder
from fcsrl.network.utils import MLP
from fcsrl.utils import DiscDist, cosine_sim_loss, soft_update

ARMS = ("short", "full", "repr", "shuffle")


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def relative(outcomes, ref):
    return outcomes - outcomes[np.arange(len(ref)), ref][:, None]


def shuffled_rows(data, eligible, seed):
    rng = np.random.default_rng(24900+seed)
    result = np.arange(len(eligible))
    for stage in range(7):
        for draw in np.unique(data["draw"]):
            idx = np.flatnonzero(eligible & (data["stage"] == stage) & (data["draw"] == draw))
            order = rng.permutation(idx)
            result[order] = np.roll(order, 1)
    assert np.all(data["day"][eligible] != data["day"][result[eligible]])
    return result


def fit(train, dev, held, seed, arm, steps=240):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    valid = train["member"] != held
    test = dev["member"] == held
    other = np.delete(np.arange(5), held)
    x, xt = train["x"], dev["x"][test]
    if arm == "full":
        x = np.column_stack((x, train["extra"]))
        xt = np.column_stack((xt, dev["extra"][test]))
    mu, scale = x[valid].mean(0), x[valid].std(0).clip(1e-5)
    state, eval_state = tensor((x-mu)/scale), tensor((xt-mu)/scale)
    outcome = relative(train["outcome"][..., [0, 1, 3]], train["ref"])
    yscale = outcome[valid][:, :, other, :].std(axis=(0, 1, 2)).clip(1e-6)
    target = tensor(outcome/yscale)
    action = tensor(10*(p.LEVELS-1))
    encoder = Encoder(x.shape[1], 2, 32, 32, [64, 64])
    head = MLP(32, [64], 3)
    modules = nn.ModuleList([encoder, head])
    aux = arm in ("repr", "shuffle")
    if aux:
        ema = deepcopy(encoder).requires_grad_(False)
        proj, post, safety = MLP(32, [64], 32), MLP(32, [64], 32), MLP(32, [64], 63)
        modules.extend([proj, post, safety])
        future = tensor((train["future"]-mu)/scale)
        safety_rows = shuffled_rows(train, valid, seed) if arm == "shuffle" else np.arange(len(valid))
        label = tensor(train["safety"])
    optimizer = torch.optim.Adam(modules.parameters(), lr=.0003)
    losses = []
    for _ in range(steps):
        row = rng.choice(np.flatnonzero(valid), 128)
        act = rng.integers(4, size=128)
        member = rng.choice(other, 128)
        zsa = encoder.zsa(encoder.zs(state[row]), action[act])
        mse = nn.functional.mse_loss(head(zsa), target[row, act, member])
        total = mse
        if aux:
            with torch.no_grad():
                following = proj(ema.zs(future[row, act, member]))
            dynamics = -cosine_sim_loss(post(proj(zsa)), following).mean()
            dist = DiscDist(safety(zsa).unsqueeze(0), -2., 4., 63)
            feasible = -dist.log_prob(label[safety_rows[row], act, member].reshape(1, -1, 1)).mean()
            total = mse + .5*dynamics + feasible
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        if aux:
            soft_update(ema, encoder, .05)
        losses.append(total.item())
    with torch.no_grad():
        z = encoder.zs(eval_state)
        hats = torch.stack([head(encoder.zsa(z, a.expand(len(z), -1))) for a in action], dim=1)
    pred = relative(hats.numpy()*yscale, dev["ref"][test])
    assert np.isfinite(pred).all() and np.isfinite(losses).all()
    return test, pred, np.asarray(losses)


def run(world, seed):
    torch.set_num_threads(1)
    train, dev = load(world, "train"), load(world, "dev")
    assert set(train["day"]).isdisjoint(dev["day"]) and len(train["x"]) == 6804 and len(dev["x"]) == 2142
    data = dict(member=dev["member"], day=dev["day"], draw=dev["draw"], stage=dev["stage"])
    for arm in ARMS:
        scores = np.full((len(dev["x"]), 4, 3), np.nan)
        curves = []
        for held in range(5):
            mask, pred, losses = fit(train, dev, held, seed, arm)
            scores[mask] = pred
            curves.append(losses)
        assert np.isfinite(scores).all()
        data[arm], data[f"loss_{arm}"] = scores, curves
    path = OUT/f"probe_{world}_{seed}.npz"
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    print(world, seed, "20 fits complete", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
