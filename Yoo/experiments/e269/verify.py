"""Verify the selected-action information boundary and independently replay small schedules."""
import numpy as np
from daily_policy import DailySelector, MODES, check_performance, operate, probabilities


def scalar(prior, days, uniforms, mode):
    history, trace = [], []
    p = None
    for t, uniform in enumerate(uniforms):
        if t == 0 or mode == "adaptive" or (mode == "frozen20" and t <= 20):
            recent = history[-12:]
            expected = prior.copy()
            for a in range(len(prior)):
                correction = sum(((cost - prior[a]) / prop for action, prop, cost in recent if action == a),
                                 start=np.zeros(3))
                expected[a] += correction / (12 + len(recent))
            valid = [a for a, row in enumerate(expected) if np.all(row[1:] <= expected[0, 1:] + 1e-7)]
            lo = min(expected[a, 0] for a in valid)
            chosen = next(a for a in valid if expected[a, 0] <= lo + 1e-7)
            p = np.array([.2 / len(prior) + .8 * (a == chosen) for a in range(len(prior))])
        a = next(i for i in range(len(p)) if i == len(p)-1 or uniform < sum(p[:i+1]))
        history.append((a, p[a], days[t, a]))
        trace.append(a)
    actual = np.mean([h[2] for h in history[20:]], axis=0)
    return trace, actual


def audit():
    prior = np.array([[40., 10., 15.], [36., 7., 15.], [29., 12., 11.]])
    p = probabilities(prior[None])[0]
    assert np.isclose(p.sum(), 1.) and p.argmax() == 1 and np.all(p > 0)
    y = prior + np.array([[4., 1., -1.], [-5., 3., 7.], [0., 11., -3.]])
    corrections = []
    for action in range(len(p)):
        learner = DailySelector(prior, 1)
        learner.observe(np.array([action]), p[[action]], y[[action]])
        corrections.append(learner.sum[0].copy())
    np.testing.assert_allclose(prior + np.tensordot(p, corrections, axes=1), y)
    rng = np.random.default_rng(101)
    data = rng.integers(1, 40, (40, 3, 3, 3)).astype(float)
    uniforms = rng.random((40, 9, 3))
    for mode in MODES:
        actual, counts, choices = operate(prior, data, uniforms, mode)
        for s in range(9):
            completions = []
            for m in range(3):
                history, avg = scalar(prior, data[:, m], uniforms[:, s, m], mode)
                np.testing.assert_array_equal(history, choices[:, s*3 + m])
                completions.append(avg)
            np.testing.assert_allclose(actual[s], np.mean(completions, axis=0))
        np.testing.assert_array_equal(counts, np.bincount(choices[20:].ravel(), minlength=3))
    one = data[:, :1].copy()
    u = uniforms[:, :1, :1]
    first, _, chosen = operate(prior, one, u, "adaptive")
    for day, arm in enumerate(chosen.ravel()):
        one[day, 0, np.arange(len(prior)) != arm] += 1e6
    after, _, same = operate(prior, one, u, "adaptive")
    np.testing.assert_array_equal(chosen, same)
    np.testing.assert_array_equal(first, after)
    assert check_performance(np.array([99.5, 1., 1.]), np.array([100., 1., 1.]))[2]
    assert not check_performance(np.array([99.5, 2., 1.]), np.array([100., 1., 1.]))[2]
    print("Independent chronological replay, selected observations, propensities and joint threshold verified.")


if __name__ == "__main__":
    audit()
