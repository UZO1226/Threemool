"""Recompute registered date decisions directly from member rows using Python's CSV reader."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def verify(source, report):
    pairs = defaultdict(dict)
    states = defaultdict(set)
    for path in sorted(source.glob("*_*.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                key = (int(row["prefix"]), int(row["seed"]), row["day"], row["model"], int(row["member"]))
                assert row["arm"] not in pairs[key]
                pairs[key][row["arm"]] = [float(row[col]) for col in ("air","nh_minutes","do_minutes")]
                states[key].add(float(row["executed"]))
    assert len(pairs) == 4000
    by_date = defaultdict(list)
    for (prefix,seed,day,model,member), actions in pairs.items():
        assert set(actions) == {"up","down","base"}
        for arm in ("up","down"):
            by_date[prefix,seed,day,model,arm].append((actions[arm], actions["base"]))
    eligible = defaultdict(set)
    for (prefix,seed,day,model,arm), branches in by_date.items():
        assert len(branches) == 5
        savings = sum(b[0] - a[0] for a,b in branches)
        preserved = all(sum(a[k] - b[k] for a,b in branches) <= 0 for k in (1,2))
        if preserved and savings >= 5:
            eligible[prefix,seed,day,"gain",arm].add(model)
        if preserved and savings >= .005 * sum(b[0] for a,b in branches):
            eligible[prefix,seed,day,"material",arm].add(model)
    with (report/"decisions.csv").open() as f:
        for row in csv.DictReader(f):
            p,s = int(row["prefix"]), int(row["seed"])
            for level in ("gain","material"):
                winners = {a:{day for (prefix,seed,day,criterion,arm),models in eligible.items()
                              if (p,s,level,a)==(prefix,seed,criterion,arm) and len(models)==2}
                           for a in ("up","down")}
                for a in winners:
                    assert len(winners[a]) == int(row[level+"_"+a])
                assert len(winners["up"] | winners["down"]) == int(row[level+"_either"])
    counts = Counter((p,s,m,len(distinct)) for (p,s,_,m,_),distinct in states.items())
    with (report/"classes.csv").open() as f:
        for row in csv.DictReader(f):
            key = (int(row["prefix"]),int(row["seed"]),row["model"],int(row["classes"]))
            assert counts.pop(key) == int(row["events"])
    assert not counts
    print("Independent check passed for 4,000 member states and 10 seed-period decisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("report",type=Path)
    args = parser.parse_args()
    verify(args.source,args.report)
