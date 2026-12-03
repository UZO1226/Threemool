"""Verify the date alignment and point estimates with recorded rows and integer scores."""
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
import os

folder = Path(os.environ.get("E1179_OUT", Path(__file__).resolve().parent))
with (folder / "windows.csv").open() as f:
    windows = list(csv.DictReader(f))
with (folder / "results.csv").open() as f:
    summary = list(csv.DictReader(f))
dates = {w["day"] for w in windows}
stream = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv")
flags = defaultdict(list)
with stream.open() as f:
    for row in csv.DictReader(f, delimiter="\t"):
        day, time = row["DATETIME"].split(" ")
        if day in dates:
            hour, minute = map(int, time.split(":")[:2])
            assert (hour * 60 + minute) == 12 + 15 * len(flags[day, "NH4"])
            flags[day, "NH4"].append(int(float(row["NH4"]) > 4))
            flags[day, "DO"].append(int(max(float(row["DO_" + str(i)]) for i in (1, 2, 3)) > 2))
            if day == max(dates) and len(flags[day, "DO"]) == 96:
                break
assert len(dates) == 81 and len(windows) == 1296
groups = defaultdict(list)
for w in windows:
    start = int(w["slot"]) * 12
    bits = flags[w["day"], w["outcome"]][start:start + 12]
    assert w["sequence"] == "".join(map(str, bits)) and sum(bits) * 15 == int(w["minutes"])
    terms = [b * 9**i * 10**(11-i) for i, b in enumerate(bits)]
    groups[w["outcome"], start].append((sum(bits), max(terms), sum(terms)))
for row in summary:
    scores = []
    for start in range(0, 96, 12):
        for a, b in combinations(groups[row["outcome"], start], 2):
            if a[0] == b[0] or row["pairs_used"] == "both_positive" and min(a[0], b[0]) == 0:
                continue
            more, less = sorted((a, b), reverse=True)
            scores.append([(more[k] > less[k]) + 0.5 * (more[k] == less[k]) for k in (1, 2)])
    assert len(scores) == int(row["pairs"])
    for k, key in enumerate(("max_accuracy", "sum_accuracy")):
        assert abs(100 * mean(v[k] for v in scores) - float(row[key])) < 1e-8
print("1296 observed windows match the facility file. All four pair counts and eight accuracies verified.")
