"""Post hoc component analysis of the frozen e155/e156 validation rollouts."""
from math import comb
import json

import numpy as np

METRICS = ("nh4", "do", "cost", "air")


def daily_values(path):
    """Aggregate episodes in date/member order and check against the rollout summary."""
    with np.load(path) as z:
        order = np.lexsort((z["member"], z["day"]))
        dates = np.arange("2021-11-10", "2021-12-20", dtype="datetime64[D]").astype(str)
        np.testing.assert_array_equal(z["day"][order], np.repeat(dates, 5))
        np.testing.assert_array_equal(z["member"][order], np.tile(np.arange(5), 40))
        components = []
        for key in ("v_nh4", "v_do", "air"):
            v = z[key][order]
            assert v.shape == (200, 95) and np.isfinite(v).all()
            components.append(v.sum(axis=1).reshape(40, 5).mean(axis=1))
    nh4, do, flow = components
    values = np.stack([nh4, do, nh4 + do, flow * .25])
    summary = json.loads(path.with_name(path.stem.removeprefix("log_") + ".json").read_text())["result"]
    np.testing.assert_allclose(values.mean(axis=1), [summary["nh4_viol_pct"] * .95,
                               summary["do_viol_pct"] * .95, summary["cost"], summary["air_m3"]])
    return values


def signed(values):
    # Use exact episode counts for the cost components. Suppress roundoff at a tie.
    signs = np.sign(np.where(np.abs(values) < 1e-10, 0., values))
    down, up = int((signs < 0).sum()), int((signs > 0).sum())
    n = down + up
    tail = sum(comb(n, k) for k in range(min(down, up) + 1))
    return dict(down=down, tie=len(values) - n, up=up,
                p_two_sided=min(1., 2 * tail / 2**n) if n else None)


def summary(deltas, block_ci):
    result = {}
    for key, days in zip(METRICS, deltas.mean(axis=0)):
        lo, hi = block_ci(days, np.random.default_rng(0))
        result[key] = [float(days.mean()), float(lo), float(hi)]
    return result


def dominates(delta):
    delta = np.where(np.abs(delta) < 1e-10, 0., delta)
    return bool((delta <= 0).all() and (delta < 0).any())


def matched_air(curves):
    """Columns NH4, DO, total, air; rows follow the three nominal scales."""
    f, p = curves
    output = dict(air_ranges=[x[:, 3].tolist() for x in curves], nominal=None, overlap=None)
    if any((np.diff(x[:, 3]) <= 0).any() for x in curves):
        return dict(output, status="nonmonotone")
    lower = max(f[0, 3], p[0, 3])
    upper = min(f[-1, 3], p[-1, 3])
    for label, air in (("nominal", f[1, 3]), ("overlap", (lower + upper) / 2)):
        if not lower <= air <= upper or (label == "overlap" and upper <= lower):
            continue
        delta = [np.interp(air, f[:, 3], f[:, k]) - np.interp(air, p[:, 3], p[:, k]) for k in (0, 1)]
        output[label] = dict(air=float(air), nh4=float(delta[0]), do=float(delta[1]), better=dominates(delta))
    return dict(output, status="checked")


def component_report(out, log_path, experiment):
    cells, matched = {}, {}
    lines = ["", "## e186 개발 분석", "",
             "이미 사용한 검증 40일이다. 단위는 23.75시간당 15분 위반 횟수와 공기 m³이다. "
             "대괄호는 날짜 블록 95% 구간이며 학습 시드 사이 변동을 포함하지 않는다.", ""]
    for ev in experiment.EVALS:
        for sm in experiment.SHIELD_MODELS:
            arm = "shield-" + sm
            def load(ctrl, seed, name):
                return daily_values(log_path(out, ev, ctrl, seed, name, "npz"))
            abac = load("abac", 0, arm) - load("abac", 0, "none")
            policy = np.stack([load("fcsrl", seed, arm) - load("ppo", seed, arm)
                               for seed in experiment.R.SEEDS])
            seeds = policy.mean(axis=2)
            cells[f"{ev}/{sm}"] = dict(shield=summary(abac[None], experiment.R.block_ci),
                                        policy=summary(policy, experiment.R.block_ci),
                                        seeds=seeds.tolist(), seed_columns=list(METRICS),
                                        signs={k:signed(v) for k,v in zip(METRICS, seeds.T)},
                                        joint=sum(dominates(v[[0, 1, 3]]) for v in seeds))
    for seed in experiment.R.SEEDS:
        curves = []
        for ctrl in ("fcsrl", "ppo"):
            points = []
            for scale in (900, 1000, 1100):
                job = dict(split="val", ev="v11", ctrl=ctrl, seed=seed, module="shield", scale=scale)
                path = experiment.E155_OUT / f"log_{experiment.R.name(job)}.npz"
                points.append(daily_values(path).mean(axis=1))
            curves.append(np.stack(points))
        matched[str(seed)] = matched_air(curves)
    for key, title in (("shield","ABAC 차단 켬 빼기 끔"), ("policy","차단 아래 FCSRL 빼기 PPO-Lag")):
        lines += [f"### {title}", "", "| 평가 / 차단 | NH4 | DO | 합산 | 공기 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for label, cell in cells.items():
            fields = [f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m,lo,hi in cell[key].values()]
            lines.append("| " + " | ".join([label, *fields]) + " |")
        lines.append("")
    lines += ["| 평가 / 차단 | 시드 | ΔNH4 | ΔDO | Δ공기 |", "| --- | ---: | ---: | ---: | ---: |"]
    for label, cell in cells.items():
        for seed, (nh4, do, _, air) in zip(experiment.R.SEEDS, cell["seeds"]):
            lines.append(f"| {label} | {seed} | {nh4:+.3f} | {do:+.3f} | {air:+,.0f} |")
    lines += ["", "공동 개선 시드 수(각 5개 중) " + ", ".join(f"{k} {v['joint']}개" for k,v in cells.items()) + ".",
              "지표별 부호 수와 양측 정확 검정은 JSON의 signs에 있다.", "",
              "| 시드 | FCSRL 기본 공기에서 ΔNH4 / ΔDO | 공통 구간 중앙 공기 | 중앙에서 ΔNH4 / ΔDO |",
              "| --- | ---: | ---: | ---: |"]
    for seed, row in matched.items():
        def fmt(pair):
            return f"{pair['nh4']:+.3f} / {pair['do']:+.3f}" if pair else "비교 불가"
        mid = row["overlap"]
        air = f"{mid['air']:,.0f}" if mid else "해당 없음"
        lines.append(f"| {seed} | {fmt(row['nominal'])} | {air} | {fmt(mid)} |")
    return dict(cells=cells, matched_air_v11=matched), lines
