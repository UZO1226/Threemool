"""Park/e109 대표 대 ABAC, 같은 공기량 비교 (Park 작성). 규칙은 README.md 를 따른다.
새 계산 없음. 대표 (Park/e44 검증, Park/e83 학습 구간 마지막 40일, 조합 5개 평균) 의 공기량에서 ABAC 곡선 (차단 위, 차단 없음) 을 날짜별로 보간해 짝짓는다.
학습 구간 마지막 40일의 ABAC 값은 학습 구간 188일 기록 (Park/e86, e87, e97) 의 마지막 40일만 쓴다.

    python run_e109.py report --e44 .. --e83 .. --e64 .. --e84 .. --e86 .. --e87 .. --e96 .. --e97 .. --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for e in ('e86', 'e96', 'e106', 'e107', 'e43'):
    sys.path.insert(0, str(HERE.parent / e))
from run_e86 import BLOCK_NOTE, ci, load_log, three  # noqa: E402
from run_e96 import curve_at  # noqa: E402
from run_e106 import per_day3  # noqa: E402
from run_e107 import mean_days  # noqa: E402
from run_e38 import COMBOS, key  # noqa: E402


def curve(specs, last40):
    out, days = [], None
    for d, n, s in specs:
        dd, nh, do, tot, air = per_day3(load_log(d, n))
        if last40:
            dd, nh, tot, air = dd[-40:], nh[-40:], tot[-40:], air[-40:]
        assert days is None or dd == days
        days = dd
        out.append({'nh4': (air.mean(), nh, s), 'tot': (air.mean(), tot, s)})
    return {k: [o[k] for o in out] for k in ('nh4', 'tot')}, days


def cmp(rep_v, air, ref, label):
    m, how = curve_at(ref, air)
    if m is None:
        return f'{label}: 판정 안 함 (대표 공기량이 ABAC 곡선 범위 밖)', None
    d = rep_v - m
    lo, hi = ci(d)
    return f'{label}: 같은 공기량의 ABAC {m.mean():.2f}% ({how}), 대표 빼기 ABAC {d.mean():+.2f}%p, 구간 {lo:+.2f} ~ {hi:+.2f}: {three(lo, hi, "대표가 낮음", "ABAC 가 낮음")}', (d.mean(), lo, hi)


def report(a):
    val_days, rn, rt, ra = mean_days([load_log(a.e44, key(c)) for c in COMBOS])
    tl_days, tn, tt, ta = mean_days([load_log(a.e83, f'rep_{key(c)}') for c in COMBOS])
    vb, d1 = curve([(a.e84, 'val_2.6', '2.6'), (a.e84, 'val_3.2', '3.2')], False)
    vn, d2 = curve([(a.e96, f'valnb{sp:g}', f'{sp:g}') for sp in (2.3, 2.6, 3.5)] + [(a.e64, 'abac54', '3.2')], False)
    tb, d3 = curve([(a.e87, 'ab2.6', '2.6'), (a.e87, 'ab2.9', '2.9'), (a.e86, 'abac_b', '3.2'), (a.e87, 'ab3.5', '3.5')], True)
    tn_, d4 = curve([(a.e97, 'abnb2.6', '2.6'), (a.e86, 'abac_nb', '3.2'), (a.e97, 'abnb3.5', '3.5')], True)
    assert d1 == val_days and d2 == val_days, '검증 날짜가 다름'
    assert d3 == tl_days and d4 == tl_days, '학습 구간 마지막 40일 날짜가 다름'
    L = [f'위반 % = 그날 한도를 넘은 스텝의 비율 (구성원 평균), 합 = NH4 % + DO %. 대표 = 조합 5개 평균. ABAC (Kp 4000, Ki 1600) 곡선은 설정값 사이 날짜별 선형 보간. {BLOCK_NOTE}', '',
         f'- 검증 40일: 대표 공기량 {ra.mean():,.0f}, NH4 {rn.mean():.2f}%, 합 {rt.mean():.2f}%',
         f'- 학습 구간 마지막 40일: 대표 공기량 {ta.mean():,.0f}, NH4 {tn.mean():.2f}%, 합 {tt.mean():.2f}% (대표는 이 날들로 학습했다)', '']
    R = {}
    for tag, rv, air, bset, nset, lab in (('v', (rn, rt), ra.mean(), vb, vn, '검증 40일'), ('t', (tn, tt), ta.mean(), tb, tn_, '학습 구간 마지막 40일')):
        for k, i, nm in (('tot', 1, '합'), ('nh4', 0, 'NH4')):
            for ref, rn_ in ((bset, '차단 위 ABAC'), (nset, '차단 없는 ABAC')):
                s, r = cmp(rv[i], air, ref[k], f'{lab}, {nm}, 대표 대 {rn_}')
                L.append('- ' + s)
                R[(tag, k, rn_)] = r
    v = lambda r: '판정 안 함' if r is None else three(r[1], r[2], '대표가 낮음', 'ABAC 가 낮음')  # noqa: E731
    L += ['', '## 판정', '',
          f"- H1 (검증 40일, 합, 대표 대 차단 위 ABAC): {v(R[('v', 'tot', '차단 위 ABAC')])}",
          f"- H2 (학습 구간 마지막 40일, 합, 대표 대 차단 위 ABAC): {v(R[('t', 'tot', '차단 위 ABAC')])}",
          f"- H3 (검증 40일, 합, 대표 대 차단 없는 ABAC): {v(R[('v', 'tot', '차단 없는 ABAC')])}",
          f"- H4 (학습 구간 마지막 40일, 합, 대표 대 차단 없는 ABAC): {v(R[('t', 'tot', '차단 없는 ABAC')])}",
          f"- H5 (검증 40일, NH4 만, 대표 대 차단 위 ABAC): {v(R[('v', 'nh4', '차단 위 ABAC')])}",
          f"- H6 (학습 구간 마지막 40일, NH4 만, 대표 대 차단 위 ABAC): {v(R[('t', 'nh4', '차단 위 ABAC')])}"]
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['report'])
    for k in ('e44', 'e83', 'e64', 'e84', 'e86', 'e87', 'e96', 'e97', 'md'):
        p.add_argument(f'--{k}', required=True)
    report(p.parse_args())


if __name__ == '__main__':
    main()
