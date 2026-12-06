"""Park/e107 대표 대 공식 PPO-Lag 의 같은 공기량 비교, 공기 배율 곡선 (Park 작성). 규칙은 README.md 를 따른다.
공식 PPO-Lag (seed 0 ~ 4, 차단 없음, dw_runs/ppo_s*) 의 정책 공기량에 배율 0.80 ~ 1.00 을 곱한 곡선 (Park/e43 의 ScaledPolicy 방식) 을 검증 40일과
학습 구간 마지막 40일에서 스텝 기록과 함께 돌린다. 대표 (검증 Park/e44, 학습 구간 마지막 40일 Park/e83) 의 공기량에서 곡선을 날짜별로 보간해 짝짓는다.

    python run_e107.py run --stage val|trainlast --part <i> --nparts N --data .. --surrogate .. --runs <runs> --out <결과>/e107   (val 과 trainlast 를 차례로)
    python run_e107.py report --out <결과>/e107 --e44 <결과>/e44 --e83 <결과>/e83 --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for e in ('e86', 'e96', 'e106', 'e43'):
    sys.path.insert(0, str(HERE.parent / e))
from run_e86 import BLOCK_NOTE, ci, load_log, run_chunks, three  # noqa: E402
from run_e96 import curve_at  # noqa: E402
from run_e106 import per_day3  # noqa: E402
from run_e38 import COMBOS, key  # noqa: E402
from run_e43 import ppo_default  # noqa: E402
from min_brake import ScaledPolicy  # noqa: E402

FS = (0.80, 0.85, 0.90, 0.95, 1.00)
SEEDS = range(5)


def jobs(stage):
    return [(f'{stage}_pf{f:.2f}_{s}', stage) for f in FS for s in SEEDS]


def maker(runs):
    def make(env, dyn, n):
        f, s = n.split('_pf')[1].split('_')
        return ScaledPolicy(ppo_default(runs, int(s)), float(f)), None
    return make


def mean_days(logs):
    """로그 목록 (묶음 또는 seed) 의 날짜별 NH4 %, 합 %, 공기량 평균."""
    rs = [per_day3(g) for g in logs]
    assert all(r[0] == rs[0][0] for r in rs)
    return rs[0][0], np.mean([r[1] for r in rs], axis=0), np.mean([r[3] for r in rs], axis=0), np.mean([r[4] for r in rs], axis=0)


def compare(rep_logs, out, label, stage):
    days, rn, rt, ra = mean_days(rep_logs)
    curve = {'nh4': [], 'tot': []}
    for f in FS:
        d, n, t, a = mean_days([load_log(out, f'{stage}_pf{f:.2f}_{s}') for s in SEEDS])
        assert d == days
        curve['nh4'].append((a.mean(), n, f'배율 {f:.2f}'))
        curve['tot'].append((a.mean(), t, f'배율 {f:.2f}'))
    L = [f'{label}: 대표 공기량 {ra.mean():,.0f}, NH4 {rn.mean():.2f}%, 합 {rt.mean():.2f}%. PPO-Lag 배율 곡선: ' + ', '.join(f'{s} {a:,.0f} / 합 {t.mean():.2f}%' for (a, t, s) in curve['tot'])]
    out_r = {}
    for k, v, nm in (('nh4', rn, 'NH4'), ('tot', rt, '합')):
        m, how = curve_at(curve[k], ra.mean())
        if m is None:
            L.append(f'- {nm}: 판정 안 함 (대표 공기량이 PPO-Lag 곡선 범위 밖)')
            out_r[k] = None
            continue
        d = v - m
        lo, hi = ci(d)
        out_r[k] = (d.mean(), lo, hi)
        L.append(f'- {nm}: PPO-Lag 같은 공기량 {m.mean():.2f}% ({how}), 대표 빼기 PPO-Lag {d.mean():+.2f}%p, 구간 {lo:+.2f} ~ {hi:+.2f}: {three(lo, hi, "대표가 낮음", "PPO-Lag 가 낮음")}')
    return L, out_r


def report(a):
    L = [f'위반 % = 그날 한도를 넘은 스텝의 비율 (구성원 평균), 합 = NH4 % + DO %. {BLOCK_NOTE}', '']
    l1, r1 = compare([load_log(a.e44, key(c)) for c in COMBOS], a.out, '검증 40일', 'val')
    l2, r2 = compare([load_log(a.e83, f'rep_{key(c)}') for c in COMBOS], a.out, '학습 구간 마지막 40일', 'trainlast')
    v = lambda r: '판정 안 함' if r is None else three(r[1], r[2], '대표가 낮음', 'PPO-Lag 가 낮음')  # noqa: E731
    L += l1 + [''] + l2 + ['', '## 판정', '',
                           f"- H1 (검증 40일 같은 공기량에서 합이 대표가 낮음): {v(r1['tot'])}",
                           f"- H2 (학습 구간 마지막 40일 같은 조건): {v(r2['tot'])}",
                           f"- H3 (검증 40일 NH4 만): {v(r1['nh4'])}",
                           f"- H4 (학습 구간 마지막 40일 NH4 만): {v(r2['nh4'])}"]
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('run')
    o.add_argument('--stage', choices=['val', 'trainlast'], required=True)
    o.add_argument('--part', type=int, required=True)
    o.add_argument('--nparts', type=int, default=8)
    for k in ('data', 'surrogate', 'runs', 'out'):
        o.add_argument(f'--{k}', required=True)
    r = sub.add_parser('report')
    for k in ('out', 'e44', 'e83', 'md'):
        r.add_argument(f'--{k}', required=True)
    a = p.parse_args()
    run_chunks(a, jobs(a.stage), maker(a.runs)) if a.cmd == 'run' else report(a)


if __name__ == '__main__':
    main()
