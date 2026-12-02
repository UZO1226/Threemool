"""Distinguish specialization of time from specialization of profile at a given time."""
import numpy as np
from components import METHODS, refit_at, replay, slot, train
from inspection import NEUTRAL, Response, Rule


def probe():
    n = 28
    x = np.ones((n,7,4), np.float32)
    high = np.arange(n) % 2 == 0
    x[high, :, 2] = 3.
    volume = np.full((2,n), 100.)
    for low_code in (2, 7):
        cost = np.zeros((2,n,22,4))
        cost[:, high, 1, 0] = 4
        cost[:, ~high, low_code, 0] = 2
        rules = train(x, cost, volume)
        actual = {m:replay([rules[m]]*n, m, x)[::5] for m in METHODS}
        np.testing.assert_array_equal(actual["both"], np.where(high,1,low_code))
        if low_code == 2:
            np.testing.assert_array_equal(actual["response_only"], actual["both"])
            np.testing.assert_array_equal(actual["clock_only"], actual["neither"])
        else:
            np.testing.assert_array_equal(actual["clock_only"], actual["both"])
            assert (actual["response_only"] != actual["both"]).any()
    cancelled = refit_at(Response(Rule(7), -1, 0., 0, 0), NEUTRAL, x[:,:,:2],
                         np.zeros_like(cost), volume)
    assert slot(cancelled) == 2 and cancelled.left == 1
    print("verified independent time vs response effects, and cancellation at a fixed clock")


if __name__ == "__main__":
    probe()
