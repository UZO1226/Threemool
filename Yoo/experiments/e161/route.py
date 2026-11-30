"""Select at first arrival, freeze decisions, then score both six-hour branches."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'e160'))
import compare as audit
p = audit.p
old = p.old
sys.path.insert(0, str(HERE.parent/'e113'))
from fast_gbm import FastPredictor

ARMS = ('original', 'updated', 'obs', 'scores', 'latent', 'random')
BLOCKS = {'obs': (0,), 'scores': (0, 1), 'latent': (0, 1, 2), 'random': (0, 1, 3)}


class FastDynamics(old.E.Dynamics):
    def __init__(self, path):
        super().__init__(path)
        self.predict = FastPredictor(self.models)

    def step(self, state, exo, zone, zone_prev, member):
        x = np.column_stack([state, exo, zone / 1000, zone_prev / 1000])
        return np.clip(state + self.predict(x, member), 0, self.hi)


def get_window(seed, split, dates, rows):
    path = old.probe.SOURCE/f'{seed}_{split}_down.npz'
    if split == 'early':
        path = p.ROOT/'e88/main'/path.name
    archive, keys = old.read_candidates(path, dates)
    return archive, keys, old.before_action(rows, archive, keys)


def parts():
    splits, days = old.E.S.base.load_selected(old.E.DATA/'data.pkl')
    early, late, winter = splits['train'][:140], splits['train'][140:], splits['val']
    assert max(early) < min(late) <= max(late) < min(winter)
    return [(ds, [days[d] for d in ds]) for ds in (early, late, winter)]


@torch.no_grad()
def features(agent, seed, tensor, ranks):
    x, before, after = tensor
    enc = agent.encoder
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(16100 + seed)
        random_encoder = deepcopy(enc)
        for layer in random_encoder.modules():
            if isinstance(layer, (torch.nn.Linear, torch.nn.LayerNorm)):
                layer.reset_parameters()
    blocks = [np.column_stack((x.numpy(), ranks[0])),
              np.column_stack((ranks[1], ranks[1]-ranks[0], abs(ranks[1]-ranks[0])))]
    for encoder in (enc, random_encoder):
        z = encoder.zs(x)
        blocks.append((encoder.zsa(z, after)-encoder.zsa(z, before)).numpy())
    return blocks


def flags(scores, thresholds):
    return np.array([v <= t for v,t in zip(scores, thresholds)])


def fit_routes(train_x, winter_x, late_flags, winter_flags, labels):
    disagree = late_flags[0] != late_flags[1]
    scalers = [StandardScaler().fit(x[disagree]) for x in train_x]
    def transform(blocks, cols):
        return np.column_stack([scalers[i].transform(blocks[i])/np.sqrt(blocks[i].shape[1]) for i in cols])
    actions = dict(original=winter_flags[0], updated=winter_flags[1])
    for name, cols in BLOCKS.items():
        model = Ridge(alpha=disagree.sum()*.1, solver='svd')
        model.fit(transform(train_x, cols)[disagree], labels[disagree])
        use_updated = model.predict(transform(winter_x, cols)) > 0
        actions[name] = np.where(use_updated, winter_flags[1], winter_flags[0])
        same = winter_flags[0] == winter_flags[1]
        np.testing.assert_array_equal(actions[name][same], winter_flags[0][same])
    return actions


def freeze(seed, periods, out):
    agent = old.E.restore(seed)
    source = p.ROOT/'e88/main'/f'probe{seed}.npz'
    early, late, winter = [get_window(seed, split, *period) for split,period in
                            zip(('early','train48','winter'), periods)]
    with np.load(source) as z:
        np.testing.assert_array_equal(early[1], z['train_keys'])
        np.testing.assert_array_equal(late[1], z['keys'])
        np.testing.assert_array_equal(z['dates'], np.asarray(periods[1][0], str))
        target = (z['train_totals'][:,1] - z['train_totals'][:,0])[:,1:]
        delta = z['change']
    train = p.tensors(agent, *early[2])
    orig_tr = original_score(agent, *early[2])
    pairs = [audit.pairs_of(data[1]) for data in (late,winter)]
    inputs, decisions = [], []
    for i,(data, pair) in enumerate(zip((late,winter),pairs)):
        obs, q = data[2]
        first = pair[:,0]
        # Full late-vector predictions reproduce e159. Only first-arrival inputs enter the router.
        if i:
            obs, q = obs[first], q[first]
        tens = p.tensors(agent, obs, q)
        tr, learned = p.fit('updated', agent, seed, train, tens, target, old.weights(early[1][:,0]), 200)
        orig = original_score(agent, obs, q)
        if i == 0:
            with np.load(p.ROOT/f'e159/main/scores{seed}.npz') as z:
                np.testing.assert_array_equal(orig, z['original'])
                np.testing.assert_array_equal(learned, z['updated'])
            orig, learned = orig[first], learned[first]
            tens = [t[first] for t in tens]
        ranks = [np.searchsorted(np.sort(t), s, side='right')/len(t) for t,s in
                 ((orig_tr,orig), (tr,learned))]
        decisions.append(flags((orig,learned), (np.median(orig_tr), np.median(tr))))
        inputs.append(features(agent, seed, tens, ranks))
    bad = np.any(delta[:,1:] > p.TOL, axis=1).astype(int)
    late_picks = [np.where(f, *pairs[0].T) for f in decisions[0]]
    labels = bad[late_picks[0]] - bad[late_picks[1]]
    ref = pd.read_csv(HERE.parent/'e160/decisions.csv').set_index('seed').loc[seed]
    assert (labels == 1).sum() == ref.old_only and (labels == -1).sum() == ref.new_only
    actions = fit_routes(*inputs, *decisions, labels)
    np.savez_compressed(out/f'choices{seed}.npz', keys=winter[1], pairs=pairs[1], **actions)
    return len(labels), int((labels != 0).sum())


def original_score(agent, obs, q):
    return old.probe.head(agent, obs, q-old.R.STEP) - old.probe.head(agent, obs, q)


def get_delta(rows, archive, keys, flow, dyn, agent):
    totals = old.train_labels(rows, archive, keys, flow, dyn, agent)
    return totals[:,1] - totals[:,0]


def crosscheck(period):
    ds, rows = period
    archive, keys, (_, q) = get_window(0, 'train48', ds, rows)
    agent = old.E.restore(0)
    with np.load(p.ROOT/'e88/main/probe0.npz') as z:
        expected = z['change'][:8]
    for dyn in (old.E.Dynamics, FastDynamics):
        got = get_delta(rows, archive, keys[:8], q[:8], dyn(old.E.DATA/'surrogate.pkl'), agent)
        np.testing.assert_allclose(got[:,0], expected[:,0], atol=.03, rtol=0)
        np.testing.assert_allclose(got[:,1:], expected[:,1:], atol=1e-6, rtol=0)


def score(seed, period, dyn, out):
    dates, rows = period
    archive, keys, (_, q) = get_window(seed, 'winter', dates, rows)
    with np.load(out/f'choices{seed}.npz') as z:
        np.testing.assert_array_equal(keys, z['keys'])
        pairs = audit.pairs_of(keys)
        np.testing.assert_array_equal(pairs, z['pairs'])
        decisions = {arm:z[arm] for arm in ARMS}
    delta = get_delta(rows, archive, keys, q, dyn, old.E.restore(seed))
    np.savez_compressed(out/f'winter{seed}.npz', keys=keys, delta=delta)
    bad = (delta[:,1:] > p.TOL).any(axis=1)
    keep = np.zeros(len(keys), bool)
    keep[pairs.ravel()] = True
    selected = {arm:np.where(f,*pairs.T) for arm,f in decisions.items()}
    orig, updated = selected['original'], selected['updated']
    win = bad[orig] & ~bad[updated]
    lose = ~bad[orig] & bad[updated]
    records = []
    for arm, pick in selected.items():
        take = np.zeros(len(keys), bool)
        take[pick] = True
        assert take.sum() == len(pairs) and np.all(take[pairs].sum(1) == 1)
        result = old.summary(keys[keep], delta[keep], ~bad[keep], take[keep])
        air, nh, do, excess = result['delta']
        changed = pick != orig
        rescued = (win & changed).sum()
        added = (lose & changed).sum()
        assert bad[pick].sum() == bad[orig].sum() - rescued + added
        records.append(dict(seed=seed, arm=arm, candidates=len(keys), days=result['dates'],
                            cuts=len(pairs), disagree=(orig!=updated).sum(), opportunity=win.sum(),
                            risk=lose.sum(), rescued=rescued, added=added, switches=changed.sum(),
                            harmed=bad[pick].sum(), air=air, nh_minutes=15*nh, do_minutes=15*do,
                            nh_excess=excess))
    return records


def main(mode, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    periods = parts()
    out.mkdir(parents=True, exist_ok=True)
    if mode == 'check':
        crosscheck(periods[1])
        return
    def hashes():
        return {str(s):hashlib.sha256((out/f'choices{s}.npz').read_bytes()).hexdigest() for s in range(5)}
    seal = out/'choices.sha256.json'
    if mode == 'freeze':
        training = [freeze(s, periods, out) for s in range(5)]
        assert np.sum(training, axis=0).tolist() == [709,78]
        seal.write_text(json.dumps(hashes(), indent=2))
        print('Frozen all five seeds', training)
    else:
        assert json.loads(seal.read_text()) == hashes()
        dyn = FastDynamics(old.E.DATA/'surrogate.pkl')
        records = []
        for seed in range(5):
            records.extend(score(seed, periods[2], dyn, out))
            print('Scored seed', seed, flush=True)
        pd.DataFrame(records).to_csv(out/'metrics.csv',index=False)
        assert json.loads(seal.read_text()) == hashes()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode',choices=('check','freeze','score'))
    ap.add_argument('--out',type=Path,default=p.ROOT/'e161/main')
    a = ap.parse_args()
    main(a.mode,a.out)
