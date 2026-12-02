"""Park/e102 검증 40일의 NH4 가 높은 날 7일에서 차단이 NH4 를 놓치는 까닭 (Park 작성). 규칙은 README.md 를 따른다.
새 계산 없음. 차단 위 ABAC 설정값 3.2 기록 (학습 구간 188일 Park/e86, 검증 40일 Park/e84) 에서, 차단 없는 설정값 3.2 의
하루 NH4 위반 5% 초과 날의 NH4 위반 스텝을 세 갈래로 나눈다: 공기가 한도 근처 (용량), 차단이 그 스텝이나 바로 앞 스텝에 개입 (개입했는데 위반),
둘 다 아님 (놓침).

    python run_e102.py report --e64 <결과>/e64 --e84 <결과>/e84 --e86 <결과>/e86 --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
sys.path.insert(0, str(HERE.parent / 'e96'))
from run_e86 import load_log  # noqa: E402
from run_e96 import per_day  # noqa: E402
from darrow_env import AIR_MAX  # noqa: E402

SAT = 0.95
HIGH = 5.0
GAP = 0.15


def split(nb, br):
    days, v, _ = per_day(nb)
    high = {d for d, x in zip(days, v) if x > HIGH}
    rows = np.array([d in high for d in br['day']])
    vi = br['v_nh4'][rows] > 0
    air = br['air'][rows]
    used = br['used'][rows] > 0
    prev = np.concatenate([np.zeros((used.shape[0], 1), bool), used[:, :-1]], axis=1)
    sat = vi & (air >= SAT * AIR_MAX)
    act = vi & ~sat & (used | prev)
    miss = vi & ~sat & ~(used | prev)
    n = vi.sum()
    return len(high), int(n), sat.sum() / n, act.sum() / n, miss.sum() / n


def report(a):
    tr = split(load_log(a.e86, 'abac_nb'), load_log(a.e86, 'abac_b'))
    va = split(load_log(a.e64, 'abac54'), load_log(a.e84, 'val_3.2'))
    L = [f'NH4 위반 스텝 (구성원 x 스텝) 을 날의 칸 (차단 없는 설정값 3.2 의 하루 NH4 위반 {HIGH:g}% 초과 날) 안에서 센다. 용량 = 공기가 {SAT:.0%} x 최대 공기 이상.', '',
         '| 구간 | 높은 날 수 | 위반 스텝 수 | 용량 | 개입했는데 위반 | 놓침 |', '| --- | --- | --- | --- | --- | --- |']
    for lab, r in (('학습 구간 188일', tr), ('검증 40일', va)):
        L.append(f'| {lab} | {r[0]} | {r[1]} | {r[2]:.1%} | {r[3]:.1%} | {r[4]:.1%} |')
    d_sat, d_miss = va[2] - tr[2], va[4] - tr[4]
    if d_miss > GAP and d_miss >= d_sat:
        h = '놓침 쪽 (차단이 개입하지 않은 채 위반이 늘어남, 예측 쪽 문제)'
    elif d_sat > GAP:
        h = '용량 쪽 (공기가 한도에 닿은 채 위반, 공기를 더 줄 수 없음)'
    else:
        h = '가르지 못함'
    L += ['', f'검증 빼기 학습: 용량 {d_sat:+.1%}p, 놓침 {d_miss:+.1%}p, 개입했는데 위반 {va[3] - tr[3]:+.1%}p', '', '## 판정', '',
          f'- H1 (검증 높은 날의 위반 스텝에서 놓침 몫이 학습 구간보다 {GAP:.0%}p 넘게 크고 용량 몫 증가 이상): {"지지" if "놓침" in h else "지지 안 됨"}',
          f'- H2 (용량 몫이 {GAP:.0%}p 넘게 큼): {"지지" if "용량" in h else "지지 안 됨"}',
          f'- 결론: {h}. 점 비교이며 날짜 블록 구간이 아니다 (검증 높은 날 7일)']
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['report'])
    for k in ('e64', 'e84', 'e86', 'md'):
        p.add_argument(f'--{k}', required=True)
    report(p.parse_args())


if __name__ == '__main__':
    main()
