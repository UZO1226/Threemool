"""Reintegrate observed air and water for every selected phase combination."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("reintegrate", HERE.parent/"e456"/"verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    directory = "e458_phase_volume_information"
    audit.run(root, HERE, directory, anchored=False)
    paths = sorted((root/directory).glob("s*/*.npz"))
    assert len(paths) == 20
    with (HERE/"choices.sha256").open("w") as stream:
        for path in paths:
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root), sep="  ", file=stream)
