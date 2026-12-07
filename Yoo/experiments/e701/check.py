"""Audit public prediction files and count near-constant-total airflow exchanges."""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timedelta
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def write(name, rows):
    with (HERE/name).open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def count_transfers(data_dir):
    manifest = json.loads((HERE.parent/"e30/data_manifest.json").read_text())
    for name in ("train_val_test_online_dataset.csv","train_val_test_dynamic_influent.csv"):
        raw = (data_dir/name).read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
        assert hashlib.sha256(raw).hexdigest()==manifest["raw_sha256"][name]
    days = set(manifest["splits"]["train"])
    pairs = list(permutations((2,3,4),2))
    occurrences = {pair:[] for pair in pairs}
    total = stable = 0
    previous = None
    with (data_dir/"train_val_test_online_dataset.csv").open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            t = datetime.fromisoformat(row["DATETIME"])
            if str(t.date()) not in days:
                previous = None
                continue
            a = tuple(float(row[f"Q_air_{i}"] or "nan") for i in range(1,6))
            if any(not math.isfinite(x) or x<0 for x in a):
                previous = None
                continue
            if previous:
                last,b = previous
                if t-last==timedelta(minutes=15) and last.date()==t.date() and sum(b)>0:
                    total += 1
                    delta = [(x-y)/sum(b) for x,y in zip(a,b)]
                    if abs(sum(delta))<=.01:
                        stable += 1
                        for i,j in pairs:
                            if delta[i]<=-.01 and delta[j]>=.01 and all(abs(delta[k])<=.005 for k in range(5) if k not in (i,j)):
                                occurrences[i,j].append(t.date())
            previous = t,a
    assert len(days)==188
    write("redistribution.csv",[dict(from_air=i+1,to_air=j+1,paired=total,stable_total=stable,
        occurrences=len(occurrences[i,j]),days=len(set(occurrences[i,j]))) for i,j in pairs])


def check_predictions(repo):
    result = []
    for run in sorted(repo.glob("wwtp_rnn_mlflow/wwtp_rnn_bundle/mlruns/*/*/params")):
        pred = list((run.parent/"artifacts").glob("*test_predictions.csv"))
        if not pred:
            continue
        with pred[0].open() as stream:
            rows = list(csv.DictReader(stream))
        times = [datetime.fromisoformat(r["timestamp"]) for r in rows]
        y = [float(r["y_true"]) for r in rows]
        v = [float(r["y_pred"]) for r in rows]
        selected = [i for i in range(1,len(y)) if times[i]-times[i-1]==timedelta(minutes=15)]
        full = math.sqrt(sum((a-b)**2 for a,b in zip(y,v))/len(y))
        logged = float((run.parent/"metrics/rmse").read_text().splitlines()[-1].split()[1])
        assert abs(logged-full)<1e-6
        def error(values):
            return math.sqrt(sum((y[i]-p)**2 for i,p in zip(selected,values))/len(selected))
        result.append(dict(target=(run/"target").read_text().strip(),model=(run/"architecture").read_text().strip(),
            run=run.parent.name,n_all=len(y),rmse_all=full,n_paired=len(selected),
            rmse_paired=error(v[i] for i in selected),rmse_persistence=error(y[i-1] for i in selected)))
    assert len(result)==4
    write("public_predictions.csv",result)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("li_original_data",type=Path)
    cli.add_argument("hydrodrip_repo",type=Path)
    args = cli.parse_args()
    count_transfers(args.li_original_data)
    check_predictions(args.hydrodrip_repo)
