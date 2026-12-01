"""Fit two output-layer directions to contemporaneous water quality and train with daily constraints."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

exp = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(exp))
from e264.report import report
sys.path.insert(0, str(exp / "e264"))
from head import ActionHead, HistoricalStudy, WORLDS


def quality_directions(hidden, quality):
    centered = hidden - hidden.mean(axis=0)
    sd_y = quality.std(axis=0, ddof=1)
    assert sd_y.min() > 0
    quality = (quality - quality.mean(axis=0)) / sd_y
    model = PLSRegression(n_components=2, scale=False).fit(hidden, quality)
    scores = model.transform(hidden)
    np.testing.assert_allclose(centered @ model.x_rotations_, scores, atol=1e-9)
    sd = scores.std(axis=0, ddof=1)
    assert np.isfinite(sd).all() and sd.min() > 1e-8
    directions = model.x_rotations_.T
    sign = np.sign(directions[np.arange(2), abs(directions).argmax(axis=1)])
    basis = directions * (sign / sd)[:, None]
    scaled = centered @ basis.T
    np.testing.assert_allclose(np.cov(scaled.T), np.eye(2), atol=1e-8)
    explained = (scores**2).sum(axis=0) * (model.x_loadings_**2).sum(axis=0) / (centered**2).sum()
    assert (explained >= 0).all() and explained.sum() <= 1 + 1e-8
    return basis, explained


class WaterHead(ActionHead):
    def __init__(self, agent, observations):
        super().__init__(agent, observations)
        quality = np.column_stack([observations[:, 0], observations[:, 2:5].max(axis=1)]).astype(float)
        self.basis, self.explained = quality_directions(self.hidden(observations), quality)


def use_fixed_basis(study, task):
    # Persist the full-precision fit for reruns and install the actual learned coordinates for evaluation.
    path = study.out / "basis.npz"
    learned = study.out / "fit.npz"
    if task == "evaluate" or (study.out / "weights.csv").exists():
        source = learned
    elif path.exists():
        source = path
    else:
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez(stream, basis=study.head.basis, center=study.head.center, explained=study.head.explained)
        temp.replace(path)
        return
    with np.load(source) as stored:
        for name in ("basis", "center", "explained"):
            value = stored[name]
            np.testing.assert_allclose(getattr(study.head, name), value, rtol=2e-7, atol=2e-7)
            setattr(study.head, name, value)
    study.head.verify(study.check_observations)


def link_shared(previous, folder):
    # Numerical coordinate names only coincide physically when both hidden directions are zero.
    for source in previous.glob("*/*/*.npz"):
        coords = source.stem.split("_")
        if len(coords) != 3 or any(float.fromhex(v) != 0 for v in coords[1:]):
            continue
        with np.load(source) as f:
            np.testing.assert_array_equal(f["theta"], [float.fromhex(v) for v in coords])
        dest = folder / source.relative_to(previous)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.hardlink_to(source)


def toy():
    rng = np.random.default_rng(177)
    raw = rng.normal(size=(100, 5))
    q, _ = np.linalg.qr(raw - raw.mean(axis=0))
    hidden = q * [30, 20, 10, 2, 1]
    quality = q[:, 3:]
    basis, _ = quality_directions(hidden, quality)
    scores = (hidden - hidden.mean(axis=0)) @ basis.T
    weights = np.linalg.lstsq(scores, quality, rcond=None)[0]
    np.testing.assert_allclose(scores @ weights, quality, atol=1e-9)
    assert np.max(abs(np.corrcoef(hidden[:, 0], quality[:, 0])[0, 1])) < 1e-8


def compare(folder, previous):
    cols = ["seed", "period", "world", "method"]
    pls, pca = [pd.read_csv(directory / "metrics.csv").set_index(cols).sort_index()
                for directory in (folder, previous)]
    pd.testing.assert_index_equal(pls.index, pca.index)
    table = pls.join(pca, lsuffix="_pls", rsuffix="_pca")
    table.to_csv(folder / "comparison.csv")
    verdicts = [pd.read_csv(directory / "verdict.csv").set_index("seed") for directory in (folder, previous)]
    joint = verdicts[0].join(verdicts[1], lsuffix="_pls", rsuffix="_pca", validate="one_to_one")
    joint["gained_with_pls"] = joint.separate_pls & ~joint.separate_pca
    joint["lost_with_pls"] = ~joint.separate_pls & joint.separate_pca
    joint.to_csv(folder / "basis_verdict.csv")
    weights, old_weights = [pd.read_csv(directory / "weights.csv", float_precision="round_trip")
                            for directory in (folder, previous)]
    coordinates = ["bias", "pc1", "pc2"]
    old_weights = old_weights.set_index(["seed", "method"])
    for row in weights.itertuples():
        theta = np.array([getattr(row, name) for name in coordinates])
        old = old_weights.loc[(row.seed, row.method), coordinates].to_numpy()
        if not theta[1:].any() and np.array_equal(theta, old):
            pairs = table.xs((row.seed, row.method), level=("seed", "method"))
            for metric in ("saving_pct", "air", "nh", "do", "passed"):
                np.testing.assert_array_equal(pairs[metric + "_pls"], pairs[metric + "_pca"])
    weights.rename(columns={"pc1": "pls1", "pc2": "pls2", "initial_pc1": "initial_pls1",
                            "initial_pc2": "initial_pls2"}).to_csv(folder / "pls_weights.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("probe", "learn", "evaluate", "report"))
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, nargs="?", choices=range(10, 15))
    args = p.parse_args()
    folder = args.out / "quality_pls"
    if args.task == "report":
        report(folder)
        compare(folder, args.previous)
    else:
        if args.seed is None:
            p.error("A seed is required for this stage")
        where = folder / f"s{args.seed}"
        where.mkdir(parents=True, exist_ok=True)
        with (where / ".study.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.task != "probe" and (where / ("weights.csv" if args.task == "learn" else "metrics.csv")).is_file():
                sys.exit(0)
            link_shared(args.previous / f"s{args.seed}", where)
            study = HistoricalStudy(args.seed, folder, head_type=WaterHead)
            use_fixed_basis(study, args.task)
            if args.task == "probe":
                toy()
                # A pure bias update must be identical to the old PCA head at every probed observation.
                base = study.head
                base.set(np.array([.5, 0., 0.]))
                first = study.agent.act_det(study.check_observations)
                base.set(np.zeros(3))
                old = ActionHead(study.agent, study.check_observations)
                old.set(np.array([.5, 0., 0.]))
                np.testing.assert_array_equal(first, study.agent.act_det(study.check_observations))
                base.set(np.zeros(3))
                for world in WORLDS:
                    study.run("early", np.zeros(3), world, probe=True)
                print("Two score directions, restored actions, shared bias and archived commands matched.")
            elif args.task == "learn":
                study.learn()
            else:
                study.evaluate()
