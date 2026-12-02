"""Exhaustively compare the prefix-sum learner with direct scoring on small tied sensor data."""
from itertools import product

import numpy as np

from direct import FEATURES, IDS, Rule, Sample, learn


def check():
    rng = np.random.default_rng(439)
    n = 7
    for trial in range(3):
        samples = []
        for _ in range(2):
            x = rng.integers(0, 3, (n, len(FEATURES))).astype(float)
            x[-1] = np.inf
            active = np.arange(n) < n-1
            neutral = np.tile([40000., 90., 45., 2.], (n, 2, 1))
            outcomes = neutral[:, None] + rng.normal(size=(n, len(IDS), 2, 4)) * [400, 15, 15, .05]
            outcomes[-1] = neutral[-1, None]
            if trial == 2:
                outcomes[:] = neutral[:, None]
            samples.append(Sample(np.arange(n), active, x, outcomes, neutral))
        valid = np.arange(n) != 1
        fast = learn(samples, valid)
        candidates = [Rule(left=int(a), right=int(a)) for a in IDS]
        for k in range(len(FEATURES)):
            cuts = np.unique(np.concatenate([s.x[valid & s.active, k] for s in samples]))[:-1]
            candidates.extend(Rule(k, float(c), int(l), int(r)) for c, l, r in product(cuts, IDS, IDS))
        scores = []
        for rule in candidates:
            cells = []
            for s in samples:
                rows = np.flatnonzero(valid)
                picks = np.searchsorted(IDS, rule.predict(s.x[rows]))
                base = s.neutral[rows].mean(0)
                delta = s.outcomes[rows, picks].mean(0) - base
                delta[:, 0] = (100 * delta[:, 0] / base[:, 0] + .5) / .5
                delta[:, 1:3] /= 15
                delta[:, 3] = (delta[:, 3] - .05) / .05
                cells.extend(delta)
            costs = np.array(cells)
            scores.append((round(max(0, costs.max()), 10), round(costs[:, 0].max(), 10)))
        for name, count in (("fixed", len(IDS)), ("sensor", len(scores))):
            slow = candidates[min(range(count), key=scores.__getitem__)]
            assert slow == fast[name], (trial, name, slow, fast[name])
    print("independent enumeration agrees on fixed, split and all-tied cases", flush=True)


if __name__ == "__main__":
    check()
