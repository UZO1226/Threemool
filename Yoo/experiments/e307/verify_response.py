"""A single week's outcomes flip the in-sample trigger but never its cross-fitted request."""
import numpy as np
from week_response import requests, train, verify_stream


def probe():
    weeks = np.repeat(np.arange(4), 7)
    x = np.ones((28, 7, 2))
    v = np.ones((2, 28))
    cost = np.zeros((2, 28, 22, 4))
    cost[:, :, 1, 0] = 1
    for changed in (False, True):
        if changed:
            cost[:, weeks == 1, 2, 0] = 10
        def anchor_for(allowed):
            assert 3 not in allowed
            keep = np.isin(weeks, allowed)
            return train(x[keep], cost[:, keep], v[:, keep], "load")
        anchor, rules = requests(weeks, (0, 1, 2), anchor_for)
        assert anchor.fixed == (2 if changed else 1)
        for method, group in rules.items():
            result = verify_stream(group, "load", x[:21])[::5][7:14]
            expected = 2 if changed and method != "crossfit_response" else 1
            np.testing.assert_array_equal(result, np.full(7, expected))
    print("verified held-week outcome perturbation and equal-size control")


if __name__ == "__main__":
    probe()
