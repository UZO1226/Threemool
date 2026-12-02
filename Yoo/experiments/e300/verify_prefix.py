"""Check temporal order, non-anticipation, historical week exclusion and plant-specific constraints."""
import numpy as np
from match_prefix import METHODS, ObservedSchedule, eligible_days, schedule
from run_prefix import recorded_prefix


def probe():
    raw = np.zeros((84, 13, 3))
    raw[:42, 1, 0] = 3
    raw[42:, 2, 0] = 3
    cost = np.zeros((2, 84, 22, 4))
    cost[:, :42, 4, 0] = 5
    cost[:, 42:, 7, 0] = 5
    cost[:, :, 1, 0] = 100  # Best-looking schedule starts too early.
    opening = np.zeros(11)
    training = dict(obs=np.zeros((84, 11)), prefix=raw, cost=cost, volume=np.ones((2, 84)) * 100)
    use = np.ones(84, bool)
    window = raw[-1].copy()
    for method in METHODS:
        code, near = schedule(training, use, opening, window, method)
        ordered = method == "ordered_prefix"
        assert code == (7 if ordered else 4)
        np.testing.assert_array_equal(near, np.arange(4) + (42 if ordered else 0))
    cost[0, 42:, 7, 1], cost[1, 42:, 7, 1] = 2, -4
    assert schedule(training, use, opening, window, METHODS[0])[0] == 0
    dates = np.arange("2021-05-01", "2021-07-24", dtype="datetime64[D]").astype(str)
    masks = eligible_days(dates[::7], dates, "fit")
    code, near = schedule(training, masks[0], opening, raw[0], METHODS[0])
    assert code == 4 and np.all(near >= 7)
    training["cost"][:, :7] = 1e6
    training["obs"][:7] = np.nan
    k, other = schedule(training, masks[0], opening, raw[0], METHODS[0])
    assert k == code
    np.testing.assert_array_equal(other, near)
    selector = ObservedSchedule(training, masks[:1], METHODS[0])
    obs = np.zeros((5, 11))
    for step in range(13):
        obs[:, [5, 6, 9]] = raw[0, step]
        selector.observe(obs, step)
        if step == 0:
            np.testing.assert_array_equal(selector(obs, step), 0)
            assert selector.codes is None
    selector(obs, 12)
    np.testing.assert_array_equal(selector.codes, 4)
    sample = {"exo": np.arange(96 * 7, dtype=float).reshape(96, 7)}
    before = recorded_prefix(sample)
    sample["exo"][13:] = np.nan
    np.testing.assert_array_equal(recorded_prefix(sample), before)


if __name__ == "__main__":
    probe()
    print("All synthetic delayed-schedule checks passed.")
