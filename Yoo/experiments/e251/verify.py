"""Check the held-out policy returns and ranking using original paired rollout files."""
import argparse
import csv
from collections import defaultdict
from itertools import groupby
from math import isclose
from pathlib import Path
from statistics import mean


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ap(labels, scores):
    positives = sum(labels)
    if not positives:
        return float("nan")
    hits = count = total = 0
    for _, tied in groupby(sorted(zip(scores, labels), reverse=True), lambda v: v[0]):
        batch = list(tied)
        good = sum(label for _, label in batch)
        hits += good
        count += len(batch)
        total += good * hits / count
    return total / positives


def verify(source, features, report):
    original = {}
    days = defaultdict(set)
    for p in (108,148):
        for s in range(10,15):
            for m in ("raw","interpolated"):
                for r in read(source / f"{p}_{s}_{m}.csv"):
                    if r["arm"] == "up":
                        continue
                    days[p].add(r["day"])
                    k = (str(p),str(s),m,r["day"],r["member"],r["arm"])
                    assert k not in original
                    original[k] = tuple(float(r[col]) for col in ("air","nh_minutes","do_minutes"))
    path_rows = defaultdict(list)
    for r in read(features / "decisions.csv"):
        p,s,m,d,v,policy = [r[col] for col in ("prefix","seed","model","day","member","policy")]
        assert d in sorted(days[int(p)])[20:]
        pair_wins = []
        for mod in ("raw","interpolated"):
            b = original[p,s,mod,d,v,"base"]
            a = original[p,s,mod,d,v,"down"]
            pair_wins.append(b[0]-a[0]>=1 and a[1]<=b[1] and a[2]<=b[2])
        label = all(pair_wins)
        choose = float(r["score"]) > float(r["threshold"])
        assert choose == (r["chosen"]=="True") and label == (r["label"]=="True")
        b = original[p,s,m,d,v,"base"]
        a = original[p,s,m,d,v,"down" if choose else "base"]
        path_rows[p,s,m,policy].append((d,v,label,choose,float(r["score"]),[x-y for x,y in zip(a,b)]))
    assert len(path_rows) == 100
    for rec in read(report / "scores.csv"):
        k = tuple(rec[c] for c in ("prefix","seed","model","policy"))
        rows = path_rows.pop(k)
        assert len(rows) == len({(r[0],r[1]) for r in rows}) == 100
        y = [r[2] for r in rows]
        predicted = [r[3] for r in rows]
        assert sum(y)==int(rec["positives"]) and sum(predicted)==int(rec["selections"])
        assert sum(l and h for l,h in zip(y,predicted)) == int(rec["hits"])
        if sum(y):
            assert isclose(ap(y,[r[4] for r in rows]),float(rec["ap"]),abs_tol=1e-12)
        for j,col in enumerate(("air","nh","do")):
            assert isclose(mean(r[5][j] for r in rows),float(rec[col]),abs_tol=1e-8)
    assert not path_rows
    print("Verified outcomes, selected branches, strict labels and AP in 100 evaluation cells.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","features","report"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    verify(args.source,args.features,args.report)
