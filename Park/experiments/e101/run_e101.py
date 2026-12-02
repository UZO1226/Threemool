"""Park/e101 검증 40일에서 차단의 NH4 개선이 없는 까닭, 날짜를 NH4 수준별로 나눠 본다 (Park 작성). 규칙은 README.md 를 따른다.
새 계산 없음. Park/e96 의 기록과 같은 짝짓기 (같은 공기량의 차단 없는 곡선, 날짜별) 를 쓰고, 날짜를 차단 없는 설정값 3.2 의
하루 NH4 위반 % 로 네 칸 (0%, 0 초과 2 이하, 2 초과 5 이하, 5 초과) 으로 나눠 칸마다 차이를 낸다.

    python run_e101.py report --e64 <결과>/e64 --e84 <결과>/e84 --e86 <결과>/e86 --e87 <결과>/e87 --e97 <결과>/e97 --e96 <결과>/e96 --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
sys.path.insert(0, str(HERE.parent / 'e96'))
from run_e86 import BLOCK_NOTE, ci, three  # noqa: E402
from run_e96 import load_pts, shift  # noqa: E402

BINS = [('0%', lambda x: x == 0), ('0 초과 2 이하', lambda x: (x > 0) & (x <= 2)), ('2 초과 5 이하', lambda x: (x > 2) & (x <= 5)), ('5 초과', lambda x: x > 5)]
MIN_DAYS = 8       # 칸에 날짜가 이보다 적으면 판정 안 함


def report(a):
    tr_b, dtr = load_pts([(a.e87, 'ab2.6', 'a'), (a.e87, 'ab2.9', 'b'), (a.e86, 'abac_b', 'c'), (a.e87, 'ab3.5', 'd')])
    tr_n, _ = load_pts([(a.e97, 'abnb2.6', 'a'), (a.e86, 'abac_nb', 'c'), (a.e97, 'abnb3.5', 'd')])
    va_b, dva = load_pts([(a.e84, 'val_2.6', 'a'), (a.e84, 'val_3.2', 'c')])
    va_n, _ = load_pts([(a.e96, f'valnb{sp:g}', 'x') for sp in (2.3, 2.6, 3.5)] + [(a.e64, 'abac54', 'c')])
    names = {2.3: '2.3', 2.6: '2.6', 3.5: '3.5'}
    del names
    # 같은 이름표를 쓰는 e96 과 같은 점 구성 (공기량으로 정렬되어 보간)
    _, p_tr, _ = shift(tr_b, tr_n, 'tr')
    _, p_va, _ = shift(va_b, va_n, 'va')
    base = {'tr': dict(tr_n_base=[v for _, v, s in tr_n if s == 'c'][0]), 'va': dict(tr_n_base=[v for _, v, s in va_n if s == 'c'][0])}
    L = [f'ABAC 기록, Park/e96 과 같은 짝짓기. 날짜 칸은 그날 차단 없는 설정값 3.2 의 NH4 위반 % (구성원 평균). {BLOCK_NOTE}', '',
         '| 구간 | 날짜 칸 | 날짜 수 | 차단 없는 NH4 % | 차이 (차단 빼기 같은 공기량 차단 없음) | 블록 95% 구간 | 판정 |', '| --- | --- | --- | --- | --- | --- | --- |']
    res = {}
    for key, label, p in (('tr', '학습 구간 188일', p_tr), ('va', '검증 40일', p_va)):
        b = base[key]['tr_n_base']
        for nm, f in BINS:
            m = f(b)
            n = int(m.sum())
            if n < MIN_DAYS:
                L.append(f'| {label} | {nm} | {n} | | | | 판정 안 함 (날짜 {MIN_DAYS}개 미만) |')
                res[(key, nm)] = None
                continue
            lo, hi = ci(p[m])
            res[(key, nm)] = (p[m].mean(), lo, hi, n)
            L.append(f'| {label} | {nm} | {n} | {b[m].mean():.2f} | {p[m].mean():+.2f} | {lo:+.2f} ~ {hi:+.2f} | {three(lo, hi, "0 아래", "0 위")} |')
    top = lambda k: next((res.get((k, nm)) for nm, _ in reversed(BINS) if res.get((k, nm))), None)  # noqa: E731
    H1 = res.get(('tr', '5 초과')) or res.get(('tr', '2 초과 5 이하'))
    H2 = res.get(('va', '5 초과')) or res.get(('va', '2 초과 5 이하'))
    share = {k: [int(f(base[k]['tr_n_base']).sum()) for _, f in BINS] for k in base}
    L += ['', f'- 날짜 수 (0%, 0 초과 2 이하, 2 초과 5 이하, 5 초과): 학습 구간 {share["tr"]}, 검증 {share["va"]}', '', '## 판정', '']
    v = lambda r: '판정 안 함' if r is None else three(r[1], r[2])  # noqa: E731
    L += [f'- H1 (학습 구간 188일에서 NH4 가 높은 날 칸 (5 초과, 없으면 2 초과 5 이하) 의 차이 구간이 0 아래): {v(H1)}',
          f'- H2 (검증 40일에서 같은 칸의 차이 구간이 0 아래): {v(H2)}',
          f'- H3 (학습 구간 188일에서 NH4 가 높은 날 칸의 차이가 0% 칸과 0 초과 2 이하 칸의 차이보다 작음, 점 비교): '
          + ('판정 안 함' if H1 is None or not (res.get(('tr', '0%')) or res.get(('tr', '0 초과 2 이하'))) else ('지지' if H1[0] < min(r[0] for r in (res.get(('tr', '0%')), res.get(('tr', '0 초과 2 이하'))) if r) else '지지 안 됨'))]
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report')
    for k in ('e64', 'e84', 'e86', 'e87', 'e96', 'e97', 'md'):
        r.add_argument(f'--{k}', required=True)
    report(p.parse_args())


if __name__ == '__main__':
    main()
