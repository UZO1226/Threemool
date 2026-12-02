"""Aggregate saved training requests and compare the recorded daily operated actions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from week_response import METHODS
from run_load import save_complete


def summarize(root):
    study = root / "e307_week_response"
    training, operated = [], []
    for seed in range(10, 15):
        log = study / "log" / f"historical_s{seed}.log"
        for line in log.read_text().splitlines():
            if line.startswith("TRAIN_AUDIT "):
                _, stage, fold, method, n, events, activation, code = line.split()
                training.append((seed, stage, fold, method, int(n), int(events), int(activation), int(code)))
        for stage in ("fit", "check"):
            folder = study / f"s{seed}" / stage / "raw"
            upstream = root / "e302_load_crossing" / f"s{seed}" / stage / "raw" / "load.npz"
            with np.load(upstream) as trace:
                request = trace["code"][::5]
            with np.load(folder / "same_sample.npz") as trace:
                same = trace["code"][::5]
            for method in METHODS:
                with np.load(folder / (method + ".npz")) as trace:
                    code = trace["code"][::5]
                operated.append((seed, stage, method, len(code), sum(request > 0),
                                 sum((request > 0) & (code == 0)), sum((code != request) & (code > 0)),
                                 sum(code != same)))
    a = pd.DataFrame(training, columns=["seed", "stage", "held_week", "method", "days", "requests",
                                        "activation_changed_vs_same", "code_changed_vs_same"])
    b = pd.DataFrame(operated, columns=["seed", "stage", "method", "days", "requests", "cancelled",
                                        "modified_request", "different_from_same"])
    assert len(a) == 5 * (12 + 1) * 3 and not a.duplicated(list(a.columns[:4])).any()
    assert len(b) == 40 and not b.duplicated(list(b.columns[:3])).any()
    save_complete(a, study / "training_audit.csv")
    save_complete(b, study / "operated_choices.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
