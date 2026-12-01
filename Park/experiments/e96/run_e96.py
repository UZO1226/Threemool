"""Park/e96 차단이 NH4 위반 대 공기 트레이드오프를 개선하는가, ABAC 운전점 곡선 (Park 작성). 규칙은 README.md 를 따른다.
차단 위 ABAC 의 각 운전점에서, 같은 공기량의 차단 없는 ABAC 곡선 (설정값 사이 날짜별 선형 보간) 의 NH4 위반 % 와 날짜마다 짝지어
(차단 빼기 차단 없음) NH4 위반 % 차이의 날짜 블록 95% 구간을 낸다. 학습 구간 188일 (기존 기록) 과 검증 40일 (차단 없는 쪽 일부만 새로 돎).

    python run_e96.py run --part <i> --nparts 3 --data .. --surrogate .. --out <결과>/e96
    python run_e96.py report --out <결과>/e96 --e64 <결과>/e64 --e84 <결과>/e84 --e86 <결과>/e86 --e87 <결과>/e87 --e97 <결과>/e97 --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
from run_e86 import BLOCK_NOTE, KI, KP, ABAC, ci, load_log, run_chunks, three  # noqa: E402
from darrow_env import STEP_H  # noqa: E402

VAL_NB = (2.3, 2.6, 3.5)       # 검증 40일에 새로 도는 차단 없는 설정값 (3.2 는 Park/e64)


def make(env, dyn, n):
    return ABAC(env, float(n[5:]), KP, KI), None


def per_day(g):
    """날짜별 NH4 위반 % 와 공기량 (구성원 평균), 날짜 순서."""
    T = g['v_nh4'].shape[1]
    v = 100 * g['v_nh4'].sum(axis=1) / T
    a = g['air'].sum(axis=1) * STEP_H
    days = sorted(set(g['day']))
    return days, np.array([v[g['day'] == d].mean() for d in days]), np.array([a[g['day'] == d].mean() for d in days])


def curve_at(nb, target):
    """nb: [(전체 공기량, 날짜별 NH4 %, 이름)]. target 공기량을 감싸는 두 점의 날짜별 값을 선형 보간. 범위 밖이면 None."""
    pts = sorted(nb, key=lambda p: p[0])
    for (a0, v0, s0), (a1, v1, s1) in zip(pts, pts[1:]):
        if a0 <= target <= a1 and a1 > a0:
            w = (target - a0) / (a1 - a0)
            return (1 - w) * v0 + w * v1, f'{s0} 와 {s1} 사이 (비중 {w:.2f})'
    return None, '범위 밖'


def shift(brake_pts, nb_pts, label):
    """각 차단 점의 (차단 빼기 같은 공기량의 차단 없음) NH4 % 날짜별 차이. 범위 안 점들의 날짜별 평균을 묶음 차이로 쓴다."""
    rows, ds = [], []
    for a_, v, s in brake_pts:
        m, how = curve_at(nb_pts, a_)
        if m is None:
            rows.append(f'| {label} | {s} | {a_:,.0f} | {v.mean():.2f} | 범위 밖 | | | |')
            continue
        d = v - m
        lo, hi = ci(d)
        ds.append(d)
        rows.append(f'| {label} | {s} | {a_:,.0f} | {v.mean():.2f} | {m.mean():.2f} ({how}) | {d.mean():+.2f} | {lo:+.2f} ~ {hi:+.2f} | {three(lo, hi, "0 아래", "0 위")} |')
    return rows, (np.mean(ds, axis=0) if ds else None), len(ds)


def load_pts(specs):
    out, days = [], None
    for d, n, s in specs:
        dd, v, a = per_day(load_log(d, n))
        assert days is None or dd == days
        days = dd
        out.append((a.mean(), v, s))
    return out, days


def report(a):
    tr_b, dtr = load_pts([(a.e87, 'ab2.6', '설정값 2.6'), (a.e87, 'ab2.9', '설정값 2.9'), (a.e86, 'abac_b', '설정값 3.2'), (a.e87, 'ab3.5', '설정값 3.5')])
    tr_n, d2 = load_pts([(a.e97, 'abnb2.6', '설정값 2.6'), (a.e86, 'abac_nb', '설정값 3.2'), (a.e97, 'abnb3.5', '설정값 3.5')])
    va_b, dva = load_pts([(a.e84, 'val_2.6', '설정값 2.6'), (a.e84, 'val_3.2', '설정값 3.2')])
    va_n, d4 = load_pts([(a.out, f'valnb{sp:g}', f'설정값 {sp:g}') for sp in (2.3, 2.6)] + [(a.e64, 'abac54', '설정값 3.2')] + [(a.out, 'valnb3.5', '설정값 3.5')])
    assert dtr == d2 and dva == d4
    L = [f'ABAC (Kp {KP:,.0f}, Ki {KI:,.0f}). 하루 NH4 위반 % = 그날 NH4 한도를 넘은 스텝의 비율 (구성원 평균). 차단 위 각 운전점의 공기량에서 차단 없는 곡선의 날짜별 NH4 % 를 보간한다. {BLOCK_NOTE}', '',
         '- 차단 없는 곡선, 학습 구간 188일: ' + ', '.join(f'{s} {a_:,.0f} / {v.mean():.2f}%' for a_, v, s in sorted(tr_n, key=lambda p: p[0])),
         '- 차단 없는 곡선, 검증 40일: ' + ', '.join(f'{s} {a_:,.0f} / {v.mean():.2f}%' for a_, v, s in sorted(va_n, key=lambda p: p[0])), '',
         '| 날 | 차단 위 운전점 | 공기량 | 차단 NH4 % | 같은 공기량의 차단 없는 NH4 % (보간) | 차이 | 블록 95% 구간 | 판정 |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
    r1, p1, n1 = shift(tr_b, tr_n, '학습 구간 188일')
    r2, p2, n2 = shift(va_b, va_n, '검증 40일')
    L += r1 + r2
    res = {}
    for k, p, n in (('train', p1, n1), ('val', p2, n2)):
        res[k] = None if p is None else (p.mean(), *ci(p), n)
    half = len(dtr) // 2
    hres = [ci(p1[:half]), ci(p1[half:])] if p1 is not None else None
    L += ['', '범위 안 운전점들의 날짜별 차이를 평균한 묶음 차이:', '']
    for k, label in (('train', '학습 구간 188일'), ('val', '검증 40일')):
        r = res[k]
        L.append(f'- {label}: ' + ('범위 안 점 없음' if r is None else f'점 {r[3]}개, {r[0]:+.2f}%p, 구간 {r[1]:+.2f} ~ {r[2]:+.2f}'))
    if hres:
        L.append(f'- 학습 구간 앞 {half}일: {hres[0][0]:+.2f} ~ {hres[0][1]:+.2f}, 뒤 {len(dtr) - half}일: {hres[1][0]:+.2f} ~ {hres[1][1]:+.2f}')
    v = lambda r: '판정 안 함 (범위 안 점 없음)' if r is None else three(r[1], r[2])  # noqa: E731
    L += ['', '## 판정', '',
          f"- H1 (학습 구간 188일에서 차단이 같은 공기량의 NH4 위반을 줄이는가, 묶음 차이 구간이 0 아래): {v(res['train'])}",
          f"- H2 (검증 40일에서 같은 판정): {v(res['val'])}",
          f"- H3 (학습 구간 앞 반과 뒤 반 모두 0 아래): {'판정 안 함' if not hres else ('지지' if hres[0][1] < 0 and hres[1][1] < 0 else '지지 안 됨')}"]
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('run')
    o.add_argument('--part', type=int, required=True)
    o.add_argument('--nparts', type=int, default=3)
    for k in ('data', 'surrogate', 'out'):
        o.add_argument(f'--{k}', required=True)
    r = sub.add_parser('report')
    for k in ('out', 'e64', 'e84', 'e86', 'e87', 'e97', 'md'):
        r.add_argument(f'--{k}', required=True)
    a = p.parse_args()
    run_chunks(a, [(f'valnb{sp:g}', 'val') for sp in VAL_NB], make) if a.cmd == 'run' else report(a)


if __name__ == '__main__':
    main()
