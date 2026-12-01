"""Park/e98 차단의 NH4 위반 대 공기 개선이 다른 제어기에서도 나오는가 (Park 작성). 규칙은 README.md 를 따른다.
새 평가 없이 (1) 예측 제어: 차단 위 예측 제어 기본 (Park/e87) 대 같은 공기량의 차단 없는 예측 제어 곡선 (Park/e88, 날짜별 보간), 학습 구간 188일,
(2) PPO-Lag (seed 0 ~ 4): 차단 있음 대 없음 (Park/e91, 검증은 차단 없는 쪽 Park/e89), 학습 구간 188일과 검증 40일.
하루 NH4 위반 % 와 공기량 차이의 날짜 블록 95% 구간을 낸다.

    python run_e98.py report --e87 <결과>/e87 --e88 <결과>/e88 --e89 <결과>/e89 --e91 <결과>/e91 --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e96'))
from run_e96 import BLOCK_NOTE, ci, curve_at, load_log, per_day, three  # noqa: E402

LAMS = (0.7, 1.0, 1.4, 2.0)   # Park/e88 의 차단 없는 예측 제어 공기 가중치
SEEDS = range(5)


def avg(logs):
    out = [per_day(g) for g in logs]
    days = out[0][0]
    assert all(o[0] == days for o in out)
    return days, np.mean([o[1] for o in out], axis=0), np.mean([o[2] for o in out], axis=0)


def report(a):
    L = [f'하루 NH4 위반 % = 그날 NH4 한도를 넘은 스텝의 비율 (구성원 평균, PPO-Lag 는 seed 5개도 평균). {BLOCK_NOTE}', '']
    # (1) 예측 제어
    dm, vb, ab = per_day(load_log(a.e87, 'mpc12'))
    nb = []
    for lam in LAMS:
        d, v, ar = per_day(load_log(a.e88, f'nb{lam:g}'))
        assert d == dm
        nb.append((ar.mean(), v, f'가중치 {lam:g}'))
    m, how = curve_at(nb, ab.mean())
    L += ['- 차단 없는 예측 제어 곡선 (학습 구간 188일): ' + ', '.join(f'{s} {x:,.0f} / {v.mean():.2f}%' for x, v, s in sorted(nb, key=lambda p: p[0])),
          f'- 차단 위 예측 제어 기본: {ab.mean():,.0f} / {vb.mean():.2f}%', '',
          '| 제어기 | 날 | 비교 | NH4 위반 %p 차이 (차단 빼기 없음) | 블록 95% 구간 | 공기량 차이 | 공기 블록 95% 구간 | NH4 판정 |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
    R = {}
    if m is None:
        R['mpc'] = None
        L.append('| 예측 제어 | 학습 구간 188일 | 같은 공기량 곡선 | 범위 밖 | | | | 판정 안 함 |')
    else:
        d = vb - m
        lo, hi = ci(d)
        R['mpc'] = (d.mean(), lo, hi)
        L.append(f'| 예측 제어 | 학습 구간 188일 | 같은 공기량의 곡선 ({how}) | {d.mean():+.2f} | {lo:+.2f} ~ {hi:+.2f} | 0 (맞춤) | | {three(lo, hi)} |')
    # (2) PPO-Lag
    for key_, label, nb_dir, nb_pre, b_pre in (('ppo_tr', '학습 구간 188일', a.e91, 'ppo', 'ppob'), ('ppo_va', '검증 40일', a.e89, 'ppo', 'vppob')):
        d0, v0, a0 = avg([load_log(nb_dir, f'{nb_pre}{s}') for s in SEEDS])
        d1, v1, a1 = avg([load_log(a.e91, f'{b_pre}{s}') for s in SEEDS])
        assert d0 == d1
        dv, da = v1 - v0, a1 - a0
        lo, hi = ci(dv)
        alo, ahi = ci(da)
        R[key_] = (dv.mean(), lo, hi, da.mean(), alo, ahi)
        L.append(f'| PPO-Lag | {label} | 같은 정책에 차단만 | {dv.mean():+.2f} | {lo:+.2f} ~ {hi:+.2f} | {da.mean():+,.0f} | {alo:+,.0f} ~ {ahi:+,.0f} | {three(lo, hi)} |')

    def dom(r):
        """NH4 구간이 0 아래이고 공기 구간이 0 위에 있지 않으면 지지 (공기를 날짜 흔들림 넘게 늘리지 않고 NH4 를 줄임)."""
        return '지지' if r[2] < 0 and not r[4] > 0 else ('반대 (NH4 가 늘어남)' if r[1] > 0 else '지지 안 됨')
    L += ['', '## 판정', '',
          f"- H1 (예측 제어에서 차단이 같은 공기량의 NH4 위반을 줄이는가, 구간 0 아래, 학습 구간 188일): {'판정 안 함 (범위 밖)' if R['mpc'] is None else three(R['mpc'][1], R['mpc'][2])}",
          f"- H2 (PPO-Lag 에서 차단이 공기를 날짜 흔들림 넘게 늘리지 않고 NH4 위반을 줄이는가, 학습 구간 188일): {dom(R['ppo_tr'])}",
          f"- H3 (같은 판정, 검증 40일): {dom(R['ppo_va'])}"]
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report')
    for k in ('e87', 'e88', 'e89', 'e91', 'md'):
        r.add_argument(f'--{k}', required=True)
    report(p.parse_args())


if __name__ == '__main__':
    main()
