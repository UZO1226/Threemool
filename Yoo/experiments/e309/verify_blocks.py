"""Check a pooled cancellation rule that compensates water harm between unequal groups."""
import numpy as np
from run_blocks import group_scores, pick, search
from load_rule import Rule


def probe():
    n = 35
    labels = np.arange(n) >= 14
    codes = np.full(n, 4)
    x = np.ones((n, 5))
    cost = np.zeros((2, n, 22, 4))
    volume = np.full((2, n), 100.)
    cost[:, :, 4, 0] = 1
    cost[:, ~labels, 4, 1] = 1
    cost[:, labels, 4, 1] = -1
    anchor = Rule(4)
    assert search(anchor, codes, x, cost, volume, "cancel_only").left == 0
    assert pick(anchor, codes, x, cost, volume, labels, True).left == 1
    cost[:, :, 4, 1] = 0
    cost[:, ~labels, 4, 3] = .06
    assert search(anchor, codes, x, cost, volume, "cancel_only").left == 0
    assert pick(anchor, codes, x, cost, volume, labels, True).left == 1
    assert group_scores(cost[:, :, 4:5], volume, labels)[0] == 1
    assert np.isneginf(group_scores(cost[:, :, 4:5], volume, ~labels)[0])
    print("verified unequal periods, separate water limits and pooled compensation")


if __name__ == "__main__":
    probe()
