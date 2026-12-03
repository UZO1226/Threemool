"""Compare two fit-averaged targets at identical states on the development dates."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("FCSRL_RESULTS", "/home/jio/fcsrl_src/results"))
OUTPUT = Path(os.getenv("E1133_OUT", str(HERE)))
OLD = (0, 198, 1, 2, 3, 4, 5, 6)
NEW = tuple(range(113101, 113109))


def load_group(fits, days, members):
    targets = []
    for fit in fits:
        old = fit in OLD
        filename = f"e1113/dev_raw_{fit}.npz" if old else f"e1132/fit_{fit}.npz"
        with np.load(ROOT / filename) as data:
            np.testing.assert_array_equal(data["day" if old else "dev_raw_days"], days)
            if old:
                np.testing.assert_array_equal(data["member"], members)
            else:
                assert int(data["fit"]) == fit
            trace = data["trace" if old else "effect"][:, 1:]
            assert trace.shape == (135, 6, 95)
            daily = 5 * trace.mean(axis=-1)
            local = np.stack([trace[:, j, 12*(j+1):12*(j+2)].mean(axis=-1)
                              for j in range(6)], axis=1)
            targets.append(np.stack((daily, local), axis=-1))
    return np.mean(targets, axis=0)


def estimate(group_scores, nh4, ids):
    episodes = (5 * ids[:, None] + np.arange(5)).ravel()
    scores = rankdata(group_scores[episodes], axis=0)
    x = rankdata(nh4[episodes], axis=0)
    x -= x.mean(axis=0)
    scores -= scores.mean(axis=0)
    projection = np.einsum("ns,nshg->shg", x, scores) / (x*x).sum(axis=0)[:, None, None]
    residual = scores - x[:, :, None, None] * projection
    residual /= np.linalg.norm(residual, axis=0)
    daily, local = (residual[..., 0] * residual[..., 1]).sum(axis=0).mean(axis=0)
    return daily, local, local - daily


def main():
    with np.load(ROOT / "e1107/dev_raw.npz") as state:
        days, members, nh4 = state["day"], state["member"], state["state"][:, 1:, 0]
    assert (len(days), len(members)) == (27, 5)
    scores = np.stack([load_group(fits, days, members) for fits in (OLD, NEW)], axis=-1)
    offsets = (days.astype("datetime64[D]") - np.datetime64(days[0])).astype(int)
    span = offsets[-1] + 1
    index = {offset: i for i, offset in enumerate(offsets)}
    draws = [np.arange(len(days))]
    rng = np.random.default_rng(1121)
    for _ in range(399):
        starts = rng.integers(span, size=(span+3)//4)
        calendar = (starts[:, None] + np.arange(4)).ravel()[:span] % span
        draws.append(np.array([index[d] for d in calendar if d in index]))
    values = np.array([estimate(scores, nh4, ids) for ids in draws])
    assert np.isfinite(values).all()
    low, high = np.quantile(values[1:], [.025, .975], axis=0)
    labels = ["daily", "local", "local_minus_daily"]
    table = pd.DataFrame(dict(target=labels, point=values[0], lo=low, hi=high, valid=399))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    table.to_csv(OUTPUT / "ensemble.csv", index=False)
    raw = Path(os.getenv("E1133_RAW", str(ROOT / "e1133")))
    raw.mkdir(exist_ok=True, parents=True)
    details = pd.DataFrame(values, columns=labels)
    details.insert(0, "date_indices", [" ".join(map(str, d)) for d in draws])
    details.to_csv(raw / "draws.csv", index_label="draw")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
