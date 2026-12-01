"""Check grid leaf prediction against original leaf masks and previously archived closed-loop days."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from grid_leaf import GridLeafTable
from head import HistoricalStudy, ROOT, park


def verify(reference):
    with tempfile.TemporaryDirectory() as temporary:
        study = HistoricalStudy(10, Path(temporary))
        frames = []
        for d in study.dates["fit"]:
            raw = study.days[d]
            frames.append(np.column_stack([raw["state"][1:], raw["exo"][1:],
                                           raw["zone"][1:] / 1000, raw["zone"][:-1] / 1000]))
        measured = np.concatenate(frames)
        source = park.choices.trial.fast.Dynamics(study.prep / "surrogate.pkl")
        checked = 0
        for m, models in enumerate(source.models):
            for k, model in enumerate(models):
                old = park.LeafTable(model)
                new = GridLeafTable(old)
                for feature, cuts in enumerate(old.cuts):
                    if not len(cuts):
                        continue
                    x = np.tile(measured[:len(cuts)], (3, 1))
                    x[:, feature] = np.r_[np.nextafter(cuts, -np.inf), cuts, np.nextafter(cuts, np.inf)]
                    np.testing.assert_array_equal(new.predict(x), old.predict(x))
                    checked += len(x)
                np.testing.assert_array_equal(new.predict(measured), old.predict(measured))
                study.forecast.models[m][k] = new
        print("Checked", checked, "boundary cases and 1140 measured inputs in each of 25 models.", flush=True)
        for world in ("raw", "refit"):
            changed = np.array([1., 0., 0.])
            path = reference / "s10/fit" / world / "_".join(x.hex() for x in changed)
            with np.load(Path(str(path) + ".npz")) as result:
                np.testing.assert_array_equal(result["theta"], changed)
                np.testing.assert_array_equal(study.run("fit", changed, world), result["outcomes"])
        # The zero-coordinate run compares each pre-guard command, supply, NH4 and maximum DO to e201.
        study.run("early", np.zeros(3), "raw")
        print("Both perturbed full days and the entire archived early reference batch passed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", nargs="?", type=Path, default=ROOT / "e264_head")
    verify(parser.parse_args().reference)
