"""Publish the exact original cells used in the retrospective claim map."""
import csv
import json
from pathlib import Path

from ensemble import HERE, OUTPUT

cells = []


def row(claim, exp, filename, keys, columns="point,lo,hi"):
    folder = OUTPUT if exp == 1133 else HERE.parent / f"e{exp}"
    with (folder / filename).open() as src:
        matches = [r for r in csv.DictReader(src) if all(r[k] == str(v) for k, v in keys.items())]
    assert len(matches) == 1, (exp, filename, keys, len(matches))
    for col in columns.split(","):
        cells.append((claim, f"e{exp}/{filename}", json.dumps(keys, sort_keys=True), col, matches[0][col]))


def verdict(claim, exp, path):
    obj = json.loads((HERE.parent / f"e{exp}" / "verdict.json").read_text())
    for key in path.split("/"):
        obj = obj[key]
    cells.append((claim, f"e{exp}/verdict.json", path, "value", json.dumps(obj)))


for b in (1.0, 1.5):
    row(1, 1132, "concentration.csv", dict(budget=b), "point,lo,hi,valid")
    row(1, 1125, "contrasts.csv", dict(period="dev_raw", last=True, budget=b, arm="U"))
    for arm in ("N", "U"):
        row(1, 1132, "matched.csv", dict(budget=b, arm=arm, metric="nh"))
for period in ("train", "held", "dev_raw"):
    for group in ("old", "new"):
        for metric in ("air_pct", "nh", "nh_minutes", "do_minutes"):
            row(2, 1132, "operating.csv", dict(period=period, group=group, metric=metric))
for target in ("daily", "local", "local_minus_daily"):
    row(3, 1132, "agreement.csv", dict(group="new", target=target))
    row(4, 1133, "ensemble.csv", dict(target=target))
verdict(3, 1113, "pair")
for key in ("F-H", "B-D"):
    verdict(5, 1109, "positive_counts/" + key)
for exp, path in [(1107,"signal_cells"), (1108,"all/threshold_cells"), (1110,"eligible_late_cells"),
                  (1111,"eligible_late_daily"), (1112,"tree/cells_at_0.1"),
                  (1112,"direct_net/cells_at_0.1"), (1120,"date_and_seed_gain_cells")]:
    verdict(6, exp, path)
for exp, path in [(1114,"transfer_threshold_met"), (1115,"cross_met"),
                  (1116,"dev_raw/closed/F25/interval_pass"), (1116,"dev_raw/closed/nh25/interval_pass"),
                  (1117,"remaining_nh4_gain"), (1121,"dev_raw_last_1/F_cells")]:
    verdict(7, exp, path)
for group in ("original", "new"):
    for b in (1.0, 1.5, 2.0):
        row(7, 1131, "contrasts.csv", dict(group=group, budget=b, reference="H"), "point,lo,hi,valid")
for horizon in ("3h", "6h"):
    row(8, 1122, "summary.csv", dict(period="dev_raw", horizon=horizon, metric="persistence_minus_recorded"), "mean,lo,hi")
    row(9, 1130, "summary.csv", dict(horizon=horizon, family="fourier", metric="mae"))
for family in ("linear","fourier"):
    verdict(9, 1130, family+"/passed")
for k in ("A_late", "B_early", "two_period_candidate"):
    verdict(10, 1124, k)
verdict(10, 1123, "dev_raw/controls")
for p in ("held", "dev_raw"):
    for m in ("slope", "placebo"):
        row(10, 1124, "summary.csv", dict(family="A", period=p, metric=m))
    for b in (1.5, 2.0):
        row(11, 1127, "gains.csv", dict(period=p, menu="NL", method="cross", budget=b))
    for rule in ("L", "N"):
        verdict(12, 1126, p+"_last_1/maxima/"+rule)
for key in ("saving_pct","gain"):
    row(13, 1129, "results.csv", dict(rule="N25", low_bands=1, metric=key))
verdict(13, 1128, "held_to_dev_raw_N/1.5/supported")
for group in ("nh_low", "nh_high"):
    for metric in ("in_window", "later"):
        row(14, 1115, "diagnostics.csv", dict(condition="dev_raw", group=group, metric=metric), "point,day_lo,day_hi")
verdict(15, 1118, "dev_raw/neutral_mae")
verdict(15, 1119, "dev_raw/terminal_small_abs")
assert {int(c[1][1:5]) for c in cells} == set(range(1107, 1134))
with (OUTPUT / "evidence.csv").open("w") as dest:
    writer = csv.writer(dest, lineterminator="\n")
    writer.writerow(["claim", "original", "selector", "field", "value"])
    writer.writerows(cells)
print(f"{len(cells)} source cells across 27 experiments")
