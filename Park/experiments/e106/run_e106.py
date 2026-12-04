"""Park/e106 차단의 하루 위반 개선을 NH4 와 DO 몫으로 나눠 두 구간에서 본다 (Park 작성). 규칙은 README.md 를 따른다.
새 계산 없음. Park/e96 과 같은 짝짓기 (같은 공기량의 차단 없는 ABAC 곡선, 날짜별 선형 보간) 로 하루 NH4 위반 %, DO 위반 %, 둘의 합을 따로 본다.

    python run_e106.py report --e64 .. --e84 .. --e86 .. --e87 .. --e96 .. --e97 .. --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
sys.path.insert(0, str(HERE.parent / 'e96'))
from run_e86 import BLOCK_NOTE, ci, load_log, three  # noqa: E402
from run_e96 import shift  # noqa: E402
from darrow_env import STEP_H  # noqa: E402


def per_day3(g):
    """날짜별 NH4 위반 %, DO 위반 %, 둘의 합, 공기량 (구성원 평균)."""
    T = g['v_nh4'].shape[1]
    days = sorted(set(g['day']))
    a = g['air'].sum(axis=1) * STEP_H
    out = []
    for key in ('v_nh4', 'v_do'):
        v = 100 * g[key].sum(axis=1) / T
        out.append(np.array([v[g['day'] == d].mean() for d in days]))
    air = np.array([a[g['day'] == d].mean() for d in days])
    return days, out[0], out[1], out[0] + out[1], air


def pts(specs):
    comp = {'nh4': [], 'do': [], 'tot': []}
    days = None
    for d, n, s in specs:
        dd, v1, v2, v3, a = per_day3(load_log(d, n))
        assert days is None or dd == days
        days = dd
        for k, v in zip(('nh4', 'do', 'tot'), (v1, v2, v3)):
            comp[k].append((a.mean(), v, s))
    return comp, days


def report(a):
    trb, d1 = pts([(a.e87, 'ab2.6', 'a'), (a.e87, 'ab2.9', 'b'), (a.e86, 'abac_b', 'c'), (a.e87, 'ab3.5', 'd')])
    trn, d2 = pts([(a.e97, 'abnb2.6', 'a'), (a.e86, 'abac_nb', 'c'), (a.e97, 'abnb3.5', 'd')])
    vab, d3 = pts([(a.e84, 'val_2.6', 'a'), (a.e84, 'val_3.2', 'c')])
    vnb, d4 = pts([(a.e96, f'valnb{sp:g}', 'x') for sp in (2.3, 2.6, 3.5)] + [(a.e64, 'abac54', 'c')])
    assert d1 == d2 and d3 == d4
    L = [f'ABAC (Kp 4000, Ki 1600). 하루 위반 % = 그날 한도를 넘은 스텝의 비율 (구성원 평균), 합 = NH4 % + DO %. 차단 위 각 운전점의 공기량에서 차단 없는 곡선의 날짜별 값을 보간. {BLOCK_NOTE}', '',
         '| 구간 | 몫 | 차단 위 운전점 | 차이 (차단 빼기 같은 공기량의 차단 없음, %p) | 블록 95% 구간 | 판정 |', '| --- | --- | --- | --- | --- | --- |']
    res = {}
    for lab, b, n in (('학습 구간 188일', trb, trn), ('검증 40일', vab, vnb)):
        for k, kl in (('nh4', 'NH4'), ('do', 'DO'), ('tot', '합')):
            rows, p, cnt = shift(b[k], n[k], lab)
            if p is None:
                res[(lab, k)] = None
                continue
            lo, hi = ci(p)
            res[(lab, k)] = (p.mean(), lo, hi, cnt)
            L.append(f'| {lab} | {kl} | 범위 안 {cnt}개 평균 | {p.mean():+.2f} | {lo:+.2f} ~ {hi:+.2f} | {three(lo, hi, "0 아래", "0 위")} |')
    v = lambda r: '판정 안 함' if r is None else three(r[1], r[2])  # noqa: E731
    L += ['', '## 판정', '',
          f"- H1 (학습 구간 188일 DO 몫 구간이 0 아래): {v(res[('학습 구간 188일', 'do')])}",
          f"- H2 (검증 40일 DO 몫 구간이 0 아래): {v(res[('검증 40일', 'do')])}",
          f"- H3 (학습 구간 188일 합 구간이 0 아래): {v(res[('학습 구간 188일', 'tot')])}",
          f"- H4 (검증 40일 합 구간이 0 아래): {v(res[('검증 40일', 'tot')])}"]
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['report'])
    for k in ('e64', 'e84', 'e86', 'e87', 'e96', 'e97', 'md'):
        p.add_argument(f'--{k}', required=True)
    report(p.parse_args())


if __name__ == '__main__':
    main()
