"""Reintegrate observed air and water for every selected phase combination."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("reintegrate", HERE.parent/"e456"/"verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    directory = "e460_release_information"
    audit.run(root, HERE, directory, anchored=False)
    paths = sorted((root/directory).glob("s*/*.npz"))
    assert len(paths) == 20
    for path in paths:
        baseline = root/"e459_guarded_terminal_air"/path.parent.name/(path.stem+"_zero_tail.npz")
        with np.load(path) as result, np.load(baseline) as original:
            for key in ("day","member"):
                np.testing.assert_array_equal(result[key], original[key])
            np.testing.assert_array_equal(result["masks"][0], original["mask"])
    with (HERE/"choices.sha256").open("w") as stream:
        for path in paths:
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root), sep="  ", file=stream)
