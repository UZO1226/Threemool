"""Offline paired-action supervision, using only the e88 development windows."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e88'))
import selection as old

ROOT = old.ROOT
TOL = old.headroom.TOL
METHODS = ('original', 'raw', 'scratch', 'frozen', 'updated')


class PairHead(nn.Module):
    def __init__(self, method, agent, seed):
        super().__init__()
        torch.manual_seed(15900 + seed)
        if method == 'raw':
            self.encoder = None
            self.head = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 64),
                                      nn.SiLU(), nn.Linear(64, 3))
        else:
            self.encoder = deepcopy(agent.encoder)
            if method == 'scratch':
                for layer in self.encoder.modules():
                    if isinstance(layer, (nn.Linear, nn.LayerNorm)):
                        layer.reset_parameters()
            self.encoder.requires_grad_(method != 'frozen')
            torch.manual_seed(15900 + seed)
            self.head = nn.Linear(64, 3)

    def forward(self, obs, action):
        if self.encoder is None:
            return self.head(torch.cat([obs, action], dim=1))
        z = self.encoder.zsa(self.encoder.zs(obs), action)
        return self.head(z)

    def difference(self, x, before, after):
        return self(x, after) - self(x, before)


def tensors(agent, obs, air):
    a = old.R.air_to_action(air)
    b = old.R.air_to_action(air - old.R.STEP)
    return tuple(torch.as_tensor(v, dtype=torch.float32) for v in
                 (agent.obs_normalizer(obs), a[:, None], b[:, None]))


def fit(method, agent, seed, train, val, quality, weights, updates):
    model = PairHead(method, agent, seed)
    with torch.no_grad():
        x, a, b = [v[:8] for v in train]
        torch.testing.assert_close(model.difference(x,a,a), torch.zeros((len(x), 3)))
        torch.testing.assert_close(model.difference(x,a,b), -model.difference(x,b,a))
    scale = np.sqrt(np.average(quality ** 2, axis=0, weights=weights))
    target = torch.tensor(quality / np.where(scale > 0, scale, 1), dtype=torch.float32)
    weight = torch.tensor(weights, dtype=torch.float32)
    optim = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=.001)
    rng = np.random.default_rng(91590 + seed)
    for _ in range(updates):
        ix = rng.choice(len(quality), size=64, replace=False)
        pred = model.difference(*(v[ix] for v in train))
        loss = (weight[ix] * (pred - target[ix]).square().mean(1)).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    with torch.no_grad():
        return [model.difference(*data).amax(1).numpy() for data in (train, val)]


def evaluate(seed, method, train_score, score, keys, delta):
    assert np.isfinite(train_score).all() and np.isfinite(score).all()
    bad = (delta[:, 1:] > TOL).any(1)
    keep, take = old.paired_decisions(keys, -score, -np.median(train_score))
    perf = old.summary(keys[keep], delta[keep], ~bad[keep], take[keep])
    return dict(seed=seed, method=method, cuts=int(take.sum()), harmed=int(bad[take].sum()),
                harm_pct=100 * bad[take].mean(),
                auc=roc_auc_score(bad, score, sample_weight=old.weights(keys[:,0])),
                **dict(zip(('air','nh4_count','do_count','nh4_excess'), perf['delta'])))


def run_seed(seed, dates, rows, updates, hashes):
    agent = old.E.restore(seed)
    fingerprint = old.E.S.fingerprint(agent)
    source = ROOT / 'e88/main' / f'probe{seed}.npz'
    with np.load(source) as z:
        keys, vk = z['train_keys'], z['keys']
        totals, delta = z['train_totals'], z['change']
        np.testing.assert_array_equal(z['train_dates'], np.asarray(dates[:140], str))
        np.testing.assert_array_equal(z['dates'], np.asarray(dates[140:], str))
    hashes[str(source)] = old.digest(source)
    x = []
    for path, ds, subset, expected in [
        (ROOT/'e88/main'/f'{seed}_early_down.npz', dates[:140], rows[:140], keys),
        (old.probe.SOURCE/f'{seed}_train48_down.npz', dates[140:], rows[140:], vk)]:
        archive, idx = old.read_candidates(path, ds)
        hashes[str(path)] = old.digest(path)
        np.testing.assert_array_equal(idx, expected)
        obs, flow = old.before_action(subset, archive, idx)
        np.testing.assert_allclose(old.R.action_to_air(agent.act_det(obs)[:,0]), flow, rtol=0, atol=.02)
        x.append((obs, flow))
    ref = json.loads((HERE.parent/'e87/summary.json').read_text())[seed]
    path = ROOT/'e85/main'/f'probe{seed}.npz'
    hashes[str(path)] = old.digest(path)
    assert hashes[str(path)] == ref['sha256'][0]
    with np.load(path) as z:
        mask = old.headroom.nonoverlap(z['keys'])
        np.testing.assert_array_equal(z['keys'][mask], vk)
        vt = z['totals'][mask, :, -1]
    np.testing.assert_allclose(vt[:,1] - vt[:,0], delta, rtol=0, atol=TOL)
    oracle = old.headroom.summarize(vk, vt)
    assert oracle == ref['nonoverlap']
    bad = (delta[:,1:] > TOL).any(1)
    _, oracle_cut = old.paired_decisions(vk, (~bad).astype(float), .5)
    room = dict(seed=seed, train=len(keys), candidates=len(vk), harmful=int(bad.sum()),
                useful=oracle['useful'], oracle_m3=oracle['oracle_m3'], oracle_pct=oracle['oracle_pct'],
                exact_budget=int(oracle_cut.sum()), min_harmed=int(bad[oracle_cut].sum()))
    datasets = [tensors(agent, *pair) for pair in x]
    quality = (totals[:, 1] - totals[:, 0])[:, 1:]
    scores = {}
    results = []
    for method in METHODS:
        if method == 'original':
            tr, val = [old.probe.head(agent, obs, q-old.R.STEP) - old.probe.head(agent, obs, q)
                       for obs, q in x]
        else:
            tr, val = fit(method, agent, seed, *datasets, quality, old.weights(keys[:,0]), updates)
        record = evaluate(seed, method, tr, val, vk, delta)
        assert record['cuts'] == room['exact_budget'] and record['harmed'] >= room['min_harmed']
        results.append(record)
        scores[method] = val
    assert fingerprint == old.E.S.fingerprint(agent)
    return room, results, scores


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dates, rows = old.E.load_train()
    assert len(dates) == 188 and max(dates[:140]) < min(dates[140:])
    args.out.mkdir(parents=True, exist_ok=True)
    rooms, results, hashes = [], [], {}
    for seed in range(1 if args.smoke else 5):
        room, perf, scores = run_seed(seed, dates, rows, 2 if args.smoke else 200, hashes)
        rooms.append(room)
        results.extend(perf)
        np.savez_compressed(args.out / f'scores{seed}.npz', **scores)
        print('verified seed', seed, flush=True)
    pd.DataFrame(rooms).to_csv(args.out / 'headroom.csv', index=False)
    pd.DataFrame(results).to_csv(args.out / 'metrics.csv', index=False)
    (args.out / 'inputs.json').write_text(json.dumps(hashes, indent=2))
