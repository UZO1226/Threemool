"""Park/e104 유입 NH4 부하의 변화를 앞먹임으로 ABAC 에 더해 차단 위 NH4 대 공기 곡선을 더 낮추는가 (Park 작성). 규칙은 README.md 를 따른다.
앞먹임 ABAC: 공기_t = clip(공기_{t-1} + Kp (e_t - e_{t-1}) + Ki e_t + Kf (L_t - L_{t-1}), 0, 9000), L = q_in/1000 x 유입 NH4/50 (관측 값). Kf = 0 이 기존 ABAC.
학습 구간 188일에서 Kf 와 설정값을 고르고 (선택 규칙은 README), 고른 Kf 를 검증 40일에서 한 번 확인한다.

    python run_e104.py run --stage train|val [--kf <Kf>] --part <i> --nparts N --data .. --surrogate .. --out <결과>/e104
    python run_e104.py report --stage train --out <결과>/e104 --e86 .. --e87 .. --md results_train.md
    python run_e104.py report --stage val --kf <Kf> --out <결과>/e104 --e84 .. --md results_val.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
sys.path.insert(0, str(HERE.parent / 'e96'))
from run_e86 import BLOCK_NOTE, KI, KP, ABAC, brake, ci, load_log, run_chunks, three  # noqa: E402
from run_e96 import load_pts, shift  # noqa: E402
from darrow_env import AIR_MAX, air_to_action  # noqa: E402

KDS = (1500.0, 4500.0)
TRAIN_SPS = (2.9, 3.2, 3.5)
VAL_SPS = (2.6, 2.9, 3.2)


class FFABAC(ABAC):
    def __init__(self, env, sp, kp, ki, kf):
        super().__init__(env, sp, kp, ki)
        self.kf, self.l = float(kf), None

    def __call__(self, obs):
        o = np.asarray(obs, dtype=float)
        e = o[:, 0] - self.sp
        load = o[:, 5] * o[:, 9]
        if self.env.t == 0 or self.air is None or len(self.air) != len(e):
            self.air, self.e, self.l = np.asarray(self.env.x['air'][:, 0], dtype=float).copy(), e, load
        self.air = np.clip(self.air + self.kp * (e - self.e) + self.ki * e + self.kf * (load - self.l), 0.0, AIR_MAX)
        self.e, self.l = e, load
        return air_to_action(self.air)


def name(kf, sp):
    return f'ld{kf:g}_{sp:g}'


def jobs(stage, kf):
    if stage == 'train':
        return [(name(k, sp), 'train') for k in KDS for sp in TRAIN_SPS]
    return [(name(kf, sp), 'val') for sp in VAL_SPS]


def make(env, dyn, n):
    kf, sp = n[2:].split('_')
    return FFABAC(env, float(sp), KP, KI, float(kf)), brake(dyn)


def report(a):
    if a.stage == 'train':
        ref, days = load_pts([(a.e87, 'ab2.6', '2.6'), (a.e87, 'ab2.9', '2.9'), (a.e86, 'abac_b', '3.2'), (a.e87, 'ab3.5', '3.5')])
        L = [f'학습 구간 188일. 기준 = 차단 위 ABAC (Kf 0) 곡선 (Park/e87, e86). 차이 = 앞먹임 ABAC 의 NH4 % 빼기 같은 공기량의 기준 곡선 NH4 %. {BLOCK_NOTE}', '',
             '- 기준 곡선: ' + ', '.join(f'설정값 {s} {a_:,.0f} / {v.mean():.2f}%' for a_, v, s in sorted(ref, key=lambda p: p[0])), '',
             '| Kf | 설정값 | 공기량 | NH4 % | 같은 공기량 기준 NH4 % | 차이 | 블록 95% 구간 | 판정 |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
        best = None
        for kf in KDS:
            pts, d2 = load_pts([(a.out, name(kf, sp), f'설정값 {sp:g}') for sp in TRAIN_SPS])
            assert d2 == days
            rows, p, n = shift(pts, ref, f'{kf:g}')
            L += rows
            if p is not None:
                lo, hi = ci(p)
                L.append(f'| {kf:g} 묶음 | 범위 안 {n}개 | | | | {p.mean():+.2f} | {lo:+.2f} ~ {hi:+.2f} | {three(lo, hi, "0 아래", "0 위")} |')
                if hi < 0 and (best is None or p.mean() < best[1]):
                    best = (kf, p.mean(), lo, hi)
        L += ['', '## 판정', '', f'- H1 (Kf 후보 중 묶음 차이 구간이 0 아래인 것이 있음): ' + ('지지, 고른 Kf = %g (차이 %+.2f, 구간 %+.2f ~ %+.2f), 검증 40일에서 확인' % best if best else '지지 안 됨 (고를 Kf 없음, 검증 40일을 돌리지 않음)')]
    else:
        ref, dd = load_pts([(a.e84, 'val_2.6', '2.6'), (a.e84, 'val_3.2', '3.2')])
        pts, d2 = load_pts([(a.out, name(a.kf, sp), f'설정값 {sp:g}') for sp in VAL_SPS])
        assert dd == d2
        L = [f'검증 40일, Kf {a.kf:g}. 기준 = 차단 위 ABAC (Park/e84, 설정값 2.6 과 3.2 사이를 보간). {BLOCK_NOTE}', '',
             '| Kf | 설정값 | 공기량 | NH4 % | 같은 공기량 기준 NH4 % | 차이 | 블록 95% 구간 | 판정 |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
        rows, p, n = shift(pts, ref, f'{a.kf:g}')
        L += rows
        if p is None:
            L += ['', '## 판정', '', '- H2: 판정 안 함 (앞먹임 ABAC 의 공기량이 기준 곡선 범위 밖)']
        else:
            lo, hi = ci(p)
            L += ['', f'범위 안 {n}개 점의 묶음 차이 {p.mean():+.2f}%p, 구간 {lo:+.2f} ~ {hi:+.2f}', '', '## 판정', '', f'- H2 (검증 40일에서 묶음 차이 구간이 0 아래): {three(lo, hi, "지지", "반대")}']
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('run')
    o.add_argument('--stage', choices=['train', 'val'], required=True)
    o.add_argument('--kf', type=float, default=0.0)
    o.add_argument('--part', type=int, required=True)
    o.add_argument('--nparts', type=int, default=8)
    for k in ('data', 'surrogate', 'out'):
        o.add_argument(f'--{k}', required=True)
    r = sub.add_parser('report')
    r.add_argument('--stage', choices=['train', 'val'], required=True)
    r.add_argument('--kf', type=float, default=0.0)
    for k in ('out', 'md'):
        r.add_argument(f'--{k}', required=True)
    for k in ('e84', 'e86', 'e87'):
        r.add_argument(f'--{k}', default=None)
    a = p.parse_args()
    run_chunks(a, jobs(a.stage, a.kf), make) if a.cmd == 'run' else report(a)


if __name__ == '__main__':
    main()
