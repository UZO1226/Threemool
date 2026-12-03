"""Audit all physical outcomes and independently reproduce the pooled reference."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("period_physical_audit",HERE.parent/"e463"/"verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
PROJECT = "e465_date_group_policy"


def verify(root):
    audit.verify(root,PROJECT,HERE,("period","alternating","chronological"))
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                for suffix,keys in (("",("day","member","mask","trace")),("_probs",("day","member","masks","prob"))):
                    file = Path(f"s{seed}")/f"{stage}_{world}_period{suffix}.npz"
                    with np.load(root/PROJECT/file) as repeat, np.load(root/audit.PROJECT/file) as previous:
                        for key in keys:
                            np.testing.assert_array_equal(repeat[key],previous[key])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
