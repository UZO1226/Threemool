"""Publish the exact original cells used in the retrospective claim map."""
import csv
import json
from pathlib import Path

import numpy as np

from ensemble import HERE, OUTPUT, ROOT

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

# Additional cells requested in the independent review of the original map.
for source, key in [(1108,"new/contrast_cells"),(1111,"encoder_gain_cells"),(1112,"probe_gain_cells"),(1113,"rescore")]:
    verdict(5, source, key)
for period in ("held","dev_raw","dev_refit"):
    for target in ("daily","local"):
        for arm in ("F-H","feasibility"):
            row(5,1109,"summary.csv",dict(condition=period,target=target,arm=arm),"mean,seed_lo,seed_hi")
for arm in ("H","NH"):
    row(7,1116,"contrasts.csv",dict(condition="dev_raw",rule="q50",contrast="gain_F_over_"+arm,metric="nh"))
for key in ("lo","hi"):
    verdict(7,1117,key)
for horizon, metric in [("6h","clock_minus_recorded"),("3h","window_mean_error"),("3h","cut_window_magnitude")]:
    row(8,1122,"summary.csv",dict(period="dev_raw",horizon=horizon,metric=metric),"mean,lo,hi")
verdict(8,1122,"dev_raw/window_error_over_cut")
for metric in ("slope","placebo"):
    row(10,1124,"summary.csv",dict(family="B",period="held",metric=metric))
for target in ("daily","local"):
    row(4,1113,"agreement.csv",dict(condition="dev_raw",scale="member",target=target,group="halves",stage="1:6"),"point,day_lo,day_hi")
for metric in ("nh_minutes","do_minutes"):
    row(1,1132,"matched.csv",dict(budget=1.0,arm="N",metric=metric))
verdict(15,1118,"dev_raw/pairs")


# Record derived counts and their denominators as well as individual result cells.
row(10,1123,"summary.csv",dict(period="dev_raw",group="all",metric="gap_pct"),"point")
for group in ("new","old"):
    with (HERE.parent/"e1132/by_fit.csv").open() as f:
        air = [float(r["air_pct"]) for r in csv.DictReader(f) if r["period"]=="train" and r["group"]==group]
    cells.append((2,"e1132/by_fit.csv","train/"+group,"count air_pct >= 1 / total",f"{sum(v>=1 for v in air)}/{len(air)}"))
with (ROOT/"e1123/windows.csv").open() as f:
    gaps = [float(r["gap_pct"]) for r in csv.DictReader(f) if r["period"]=="dev_raw"]
cells.append((10,"e1123/windows.csv","raw: dev_raw","count gap_pct < 0 / total",f"{sum(v<0 for v in gaps)}/{len(gaps)}"))
for family in ("fourier","linear"):
    coeff = []
    for fit in range(8):
        with np.load(ROOT/f"e1130/fit_{fit}.npz") as z:
            coeff.extend(z["coef_"+family][:,15:25,0].ravel())
    cells.append((9,"e1130/fit_{0..7}.npz","raw: "+family+" NH4, current and lagged air",
                  "count coefficient == 0 / total",f"{np.count_nonzero(np.asarray(coeff)==0)}/{len(coeff)}"))

for arm in ("daily","local"):
    for b in (1.0,1.5):
        row(16,1134,"contrasts.csv",dict(reference="N",arm=arm,budget=b),"point,lo,hi,valid")

for b in (1.0,1.5):
    row(17,1135,"contrasts.csv",dict(left="share",right="full",budget=b),"point,lo,hi,valid")
    row(17,1135,"retained.csv",dict(arm="share",budget=b),"fraction")

for mode in ("persist", "clock"):
    for b in (1.0, 1.5):
        row(17,1136,"contrasts.csv",dict(mode=mode,budget=b,contrast="N_minus_new"),"point,lo,hi,valid")

for world in ("daily","clock"):
    for b in (1.0,1.5):
        row(1,1137,"contrasts.csv",dict(world=world,budget=b,contrast="U-N"),"point,lo,hi,valid")
    for metric in ("air_pct","nh"):
        row(2,1137,"operating.csv",dict(world=world,rule="N25_minus_recorded",metric=metric))

for world in ("clock", "late"):
    for budget in (1.0, 1.5):
        for contrast in ("U-new", "old-new"):
            row(1, 1138, "contrasts.csv", dict(world=world, budget=budget, contrast=contrast), "point,lo,hi,valid")

for period in ("train", "held", "dev_raw"):
    for contrast, claim in (("U-N", 1), ("N-F", 7), ("H-F", 7)):
        row(claim, 1139, "contrasts.csv", dict(period=period,budget=1.0,contrast=contrast), "point,lo,hi,valid")

for period in ("train", "held", "dev_raw"):
    row(2, 1139, "operating.csv", dict(period=period,arm="N",setting=25), "cut_fraction")
    for contrast in ("N-F", "H-F"):
        row(7, 1139, "contrasts.csv", dict(period=period,budget=1.5,contrast=contrast), "point,lo,hi,valid")
for model in ("original", "refits", "original_minus_refits"):
    row(7, 1140, "gaps.csv", dict(period="train",budget=1.0,model=model,contrast="N-F"), "point,lo,hi,valid")

row(1, 1125, "contrasts.csv", dict(period="held",last=True,budget=1.0,arm="U"), "point,lo,hi,valid")
for world in ("daily", "clock", "late"):
    row(2, 1138, "operating.csv", dict(world=world,arm="new",setting=25), "cut_fraction")
row(7, 1116, "summary.csv", dict(condition="dev_raw",mode="closed",rule="nh50",metric="air_pct"), "point")
row(7, 1116, "summary.csv", dict(condition="dev_raw",mode="closed",rule="F50",metric="nh"), "point")

for period in ("held", "dev_raw"):
    for arm in ("F", "H", "N", "U"):
        for metric in ("air_pct", "nh"):
            row(18, 1141, "operating.csv", dict(period=period, model="refits", budget=1.0, arm=arm, metric=metric), "point,lo,hi,valid")
    for ref in ("H", "N"):
        row(18, 1141, "matched_audit.csv", dict(period=period, reference=ref), "F_air_pct,gain,lo,hi,valid")

for b in (1.0, 1.5):
    for m in ("air_pct", "gain_nh", "gain_minutes", "gain_do"):
        row(19, 1143, "fit_transfer.csv", dict(budget=b, split="average", metric=m), "point,lo,hi,valid")
    for arm in ("nearest", "outcome5", "outcome1", "own_day"):
        for m in ("air_pct", "nh", "nh_minutes"):
            row(20, 1144, "neighbor_audit.csv", dict(budget=b,method=arm,metric=m), "point,lo,hi,valid")
for b in (1.0,1.5):
    for arm in ("full","persist","clock"):
        for metric in ("nh","nh_minutes","do_minutes"):
            row(21,1145,"gains.csv",dict(block="all",arm=arm,budget=b,metric=metric),"point,lo,hi,valid")
row(21,1145,"review_rank.csv",dict(condition="z_persist minus persist"))
for arm in ("last","mean","window","day"):
    row(22,1146,"alignment.csv",dict(condition=arm))
for arm in ("N","last minus N","mean minus N"):
    row(22,1146,"review_stage.csv",dict(stage=0,condition=arm))
for arm in ("measured","simulated","omit_state"):
    row(23,1147,"review_errors.csv",dict(inputs=arm),"reduction,lo,hi,fold3")
row(23,1147,"rank.csv",dict(condition="forest minus last"))
for arm in ("last","mean","simulated","omit"):
    row(24,1148,"review_windows.csv",dict(arm=arm,baseline="N",window=0))
row(24,1148,"ranks.csv",dict(condition="measured minus simulated"))
for contrast in ("forest-last","forest-N","last-N"):
    row(25,1149,"review_audit.csv",dict(period="all",contrast=contrast))
for name in ("forest-last","forest-N","F-H","F-N"):
    row(26,1150,"ranks.csv",dict(period="equal_periods",condition=name))
for budget in (1.0,1.5):
    row(27,1151,"contrasts.csv",dict(period="equal_periods",contrast="N-L",budget=budget,metric="nh"))
row(28,1152,"capacity.csv",dict(block="all",arm="L-N"))
row(28,1152,"review_scope.csv",dict(check="P-N"))
row(29,1153,"capacity.csv",dict(block="all",arm="excluded-N"))
row(29,1153,"capacity.csv",dict(block="2",arm="excluded-N"))
for block in (1,2,3):
    row(30,1154,"review_blend.csv",dict(block=block,exp="e1153"),"gain,lo,hi,capacity")
for period in (4,5):
    for component in ("sum","actual"):
        row(31,1155,"review_additive.csv",dict(period=period,budget=2.0,component=component))
for contrast in ("actual","median","L-median"):
    row(32,1156,"review_checks.csv",dict(analysis="snap",contrast=contrast))
for period in (4,5):
    for contrast in ("F-PF","H-PH","F-N","H-N","F-H"):
        row(33,1157,"contrasts.csv",dict(period=period,contrast=contrast))
for period in (4,5):
    for contrast in ("F-CF","H-CH","CF-N","CH-N","interaction"):
        row(33,1158,"contrasts.csv",dict(period=period,contrast=contrast))
assert {int(c[1][1:5]) for c in cells} == set(range(1107, 1142)) | {1143, 1144, 1145, 1146, 1147, 1148, 1149, 1150, 1151, 1152, 1153, 1154, 1155, 1156, 1157, 1158}
with (OUTPUT / "evidence.csv").open("w") as dest:
    writer = csv.writer(dest, lineterminator="\n")
    writer.writerow(["claim", "original", "selector", "field", "value"])
    writer.writerows(cells)
print(f"{len(cells)} source cells across 51 experiments")
