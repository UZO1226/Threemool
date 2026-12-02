"""Use matched historical days from other fixed actors without access to target-day effects."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e302"))
from run_load import eligible_days, load_history, main, train

PROJECT = "e303_actor_pooling"
SIGNALS = dict.fromkeys(("matched_half", "target_only", "peers_only", "undated_half"), "load")


def histories(root, seed):
    target = load_history(root, seed)
    peers = [load_history(root, s) for s in range(10, 15) if s != seed]
    for peer in peers:
        np.testing.assert_array_equal(target["day"], peer["day"])
        np.testing.assert_array_equal(target["obs"], peer["obs"])
    target["peer_cost"] = np.stack([p["cost"] for p in peers])
    target["peer_volume"] = np.stack([p["volume"] for p in peers])
    return target


def estimates(history, keep):
    local = history["cost"][:, keep]
    volume = history["volume"][:, keep]
    peer_volume = history["peer_volume"][:, :, keep]
    peer_cost = history["peer_cost"][:, :, keep].copy()
    assert (volume > 0).all() and (peer_volume > 0).all() and peer_cost.shape[:3] == peer_volume.shape
    scale = volume.sum(axis=1)[None, :] / peer_volume.sum(axis=2)
    peer_cost[..., 0] *= scale[:, :, None, None]
    pooled = peer_cost.mean(axis=0)
    return {"matched_half": (local + pooled) / 2, "target_only": local, "peers_only": pooled,
            "undated_half": (local + pooled.mean(axis=1, keepdims=True)) / 2}


def rules_for_pool(history, windows, dates, stage):
    masks = eligible_days(dates, history["day"], stage)
    unique, inverse = np.unique(masks, axis=0, return_inverse=True)
    result = {method: [None] * len(dates) for method in SIGNALS}
    for j, keep in enumerate(unique):
        for method, cost in estimates(history, keep).items():
            rule = train(windows[keep], cost, history["volume"][:, keep], "load")
            for i in np.flatnonzero(inverse == j):
                result[method][i] = rule
    return result


def verify_target(root, stage, seed):
    if stage not in ("fit", "check"):
        return
    a = root / "e302_load_crossing" / f"s{seed}"
    b = root / PROJECT / f"s{seed}"
    with np.load(a / f"rules_{stage}.npz") as old, np.load(b / f"rules_{stage}.npz") as new:
        np.testing.assert_array_equal(old["day"], new["day"])
        np.testing.assert_array_equal(old["load"], new["target_only"])
    for world in ("raw", "refit"):
        with (np.load(a / stage / world / "load.npz") as old,
              np.load(b / stage / world / "target_only.npz") as new):
            assert set(old.files) == set(new.files)
            for key in old.files:
                np.testing.assert_array_equal(old[key], new[key])


if __name__ == "__main__":
    main(PROJECT, SIGNALS, histories, rules_for_pool, verify_target)
