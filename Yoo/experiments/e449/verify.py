"""Verify all executed nominal and boundary-corrected metrics from raw traces."""
import argparse
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
import importlib.util

spec = importlib.util.spec_from_file_location("physical_trace_audit", HERE.parent/"e446"/"verify.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def check(root, report, directory, methods):
    table = pd.read_csv(report/"metrics.csv").set_index(["seed","stage","world","method","endpoint"])
    hashes = []
    for seed in range(10,15):
        hashes.extend(audit.verify(root,root/directory,seed,{m:"_"+m for m in methods},table))
    (report/"trajectories.sha256").write_text("\n".join(hashes)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    check(a.root,HERE,"e449_projected_flow_costs",("pre","projected"))
