"""Recompute onset ranks, discount sensitivity, and edge prevalence from plant windows."""
from itertools import combinations
from pathlib import Path
import numpy as np

with np.load("/home/jio/fcsrl_src/results/e1122/train_0.npz") as data:
    state = data["state"]
for name, flag in (("NH4", state[..., 0] > 4), ("DO", state[..., 2:].max(-1) > 2)):
    x = flag.reshape(81, 8, 12)
    pos = x.any(-1)
    first, count = x.argmax(-1), x.sum(-1)
    print(name, "last positive", x[..., -1].sum(), "/", pos.sum(),
          "correlation", np.corrcoef(first[pos], count[pos])[0, 1])
    for g in (0.5, 0.7, 0.9, 0.95, 0.99):
        rank = []
        costs = g ** np.arange(12) * x
        for i,j in combinations(range(81), 2):
            ok = pos[i] & pos[j] & (count[i] != count[j])
            for t in np.flatnonzero(ok):
                scores = np.array([first[j,t] - first[i,t], costs[i,t].max() - costs[j,t].max(),
                                   costs[i,t].sum() - costs[j,t].sum()])
                rank.append(np.sign(count[i,t] - count[j,t]) * np.sign(scores))
        result = (np.array(rank).mean(0) + 1) * 50
        np.testing.assert_equal(result[0], result[1])
        print(g, "onset max sum", result)
