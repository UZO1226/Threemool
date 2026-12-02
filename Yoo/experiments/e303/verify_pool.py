"""Test paired response scales, loss of date matching, and whole-week isolation across all actors."""
import numpy as np
from pool_responses import estimates, rules_for_pool


def probe():
    days = np.arange("2021-05-01", "2021-07-24", dtype="datetime64[D]").astype(str)
    rng = np.random.default_rng(303)
    n = len(days)
    local = rng.normal(size=(2, n, 22, 4))
    local[:, :, 0] = 0.
    refvol = rng.uniform(25, 100, size=(2, n))
    factors = np.arange(2., 6.)
    peers = np.repeat(local[None], 4, axis=0)
    peers[..., 0] *= factors[:, None, None, None]
    history = dict(day=days, cost=local, peer_cost=peers, volume=refvol,
                   peer_volume=factors[:, None, None] * refvol)
    x = rng.uniform(size=(n, 7, 2))
    use = np.arange(n) >= 7
    table = estimates(history, use)
    for method in ("matched_half", "peers_only", "target_only"):
        np.testing.assert_allclose(table[method], local[:, use], atol=1e-12)
    np.testing.assert_allclose(table["undated_half"].mean(axis=1), table["matched_half"].mean(axis=1))
    assert not np.allclose(table["undated_half"], table["matched_half"])
    # Reverse only the training peers' dates. The undated anchor must stay the same.
    history["peer_cost"] = peers[:, :, ::-1]
    all_days = np.ones(n, bool)
    reversed_est = estimates(history, all_days)
    history["peer_cost"] = peers
    original_est = estimates(history, all_days)
    np.testing.assert_allclose(reversed_est["undated_half"], original_est["undated_half"], atol=1e-12)
    assert not np.allclose(reversed_est["matched_half"], original_est["matched_half"])
    before = rules_for_pool(history, x, days[::7], "fit")
    x[:7] += 10000
    local[:, :7, 1:] += 10000
    peers[:, :, :7, 1:] -= 5000
    history["volume"][:, :7] *= 5
    history["peer_volume"][:, :, :7] *= 10
    after = rules_for_pool(history, x, days[::7], "fit")
    for method in before:
        assert before[method][0] == after[method][0]


if __name__ == "__main__":
    probe()
    print("Peer airflow scaling, day alignment, undated anchor and held-week checks passed.")
