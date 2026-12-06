"""Park/e110 다른 대리 모델 구성원을 환경으로 쓴 차단의 몫 재현 (Park 작성). 규칙은 README.md 를 따른다.
환경 (플랜트) 은 시드를 바꿔 새로 학습한 대리 모델 (시드 1, 2, 각 구성원 5개), 차단의 예측 모델은 원래 대리 모델이다.
차단 없는 ABAC 와 차단 위 ABAC (설정값 2.6, 3.2, 3.5) 를 검증 40일과 학습 구간 188일에서 돌려 같은 공기량 위반 차이를 낸다.

    python run_e110.py run --part <i> --nparts 6 --data .. --surrogate <원래> --plant1 .. --plant2 .. --out <결과>/e110
    python run_e110.py report --out <결과>/e110 --md results.md
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
sys.path.insert(0, str(HERE.parent / 'e96'))
sys.path.insert(0, str(HERE.parent / 'e106'))
from run_e86 import BLOCK_NOTE, KI, KP, NCHUNK, ABAC, BatchEnv, Dynamics, brake, ci, days_of, load_days, load_log, rollout_log, three  # noqa: E402
from run_e96 import shift  # noqa: E402
from run_e106 import per_day3  # noqa: E402

SPS = (2.6, 3.2, 3.5)
PLANTS = (1, 2)
SPLITS = (('val', '검증 40일'), ('train', '학습 구간 188일'))


def name(p, w, kind, sp):
    return f'p{p}_{w}_{kind}{sp:g}'


def run(a):
    splits, day_data = load_days(a.data)
    brake_dyn = Dynamics(a.surrogate)
    envs = {p: BatchEnv(day_data, Dynamics(getattr(a, f'plant{p}'))) for p in PLANTS}
    tasks = [(p, w, k, sp, c) for p in PLANTS for w, _ in SPLITS for k in ('nb', 'b') for sp in SPS for c in range(NCHUNK if w == 'train' else 1)]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for p, w, k, sp, c in tasks[a.part::a.nparts]:
        days = days_of(splits, w)
        if w == 'train':
            days = days[c::NCHUNK]
        env = envs[p]
        r, L = rollout_log(env, days, ABAC(env, sp, KP, KI), shield=brake(brake_dyn) if k == 'b' else None)
        n = name(p, w, k, sp)
        np.savez_compressed(Path(a.out) / f'log_{n}_c{c}.npz', **L)
        (Path(a.out) / f'{n}_c{c}.json').write_text(json.dumps(r, indent=2))
        print(n, c, r, flush=True)


def pts(out, p, w, k):
    comp = {'nh4': [], 'do': [], 'tot': []}
    days = None
    for sp in SPS:
        dd, v1, v2, v3, a = per_day3(load_log(out, name(p, w, k, sp)))
        assert days is None or dd == days
        days = dd
        for key, v in zip(('nh4', 'do', 'tot'), (v1, v2, v3)):
            comp[key].append((a.mean(), v, f'설정값 {sp:g}'))
    return comp


def report(a):
    L = [f'ABAC (Kp {KP:,.0f}, Ki {KI:,.0f}) 설정값 {", ".join(f"{s:g}" for s in SPS)}. 환경은 시드 1, 2 로 새로 학습한 대리 모델, 차단의 예측 모델은 원래 대리 모델. '
         f'하루 위반 % = 그날 한도를 넘은 스텝의 비율 (구성원 평균), 합 = NH4 % + DO %. 차단 위 각 운전점의 공기량에서 차단 없는 곡선의 날짜별 값을 보간. {BLOCK_NOTE}', '',
         '| 환경 | 구간 | 몫 | 범위 안 점 | 차단 없음 공기량 (설정값 3.2) | 차단 공기량 (설정값 3.2) | 차이 (차단 빼기 같은 공기량의 차단 없음, %p) | 블록 95% 구간 | 판정 |',
         '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    res = {}
    for p in PLANTS:
        for w, wl in SPLITS:
            b, n = pts(a.out, p, w, 'b'), pts(a.out, p, w, 'nb')
            for key, kl in (('nh4', 'NH4'), ('do', 'DO'), ('tot', '합')):
                _, d, cnt = shift(b[key], n[key], '')
                if d is None:
                    res[(p, w, key)] = None
                    L.append(f'| 시드 {p} | {wl} | {kl} | 0 | | | 범위 밖 | | 판정 안 함 |')
                    continue
                lo, hi = ci(d)
                res[(p, w, key)] = (d.mean(), lo, hi, cnt)
                L.append(f'| 시드 {p} | {wl} | {kl} | {cnt} | {n[key][1][0].mean():,.0f} | {b[key][1][0].mean():,.0f} | {d.mean():+.2f} | {lo:+.2f} ~ {hi:+.2f} | {three(lo, hi, "0 아래", "0 위")} |')
    v = lambda r: '판정 안 함' if r is None else three(r[1], r[2])  # noqa: E731
    L += ['', '## 판정', '']
    for tag, p, w, key, what in (('H1', 1, 'train', 'tot', '시드 1 환경 학습 구간 188일 합'), ('H2', 1, 'val', 'tot', '시드 1 환경 검증 40일 합'),
                                 ('H3', 2, 'train', 'tot', '시드 2 환경 학습 구간 188일 합'), ('H4', 2, 'val', 'tot', '시드 2 환경 검증 40일 합'),
                                 ('H5', 1, 'train', 'nh4', '시드 1 환경 학습 구간 188일 NH4'), ('H6', 2, 'train', 'nh4', '시드 2 환경 학습 구간 188일 NH4')):
        r = res[(p, w, key)]
        L.append(f'- {tag} ({what} 구간이 0 아래): ' + ('판정 안 함' if r is None else f'차이 {r[0]:+.2f}, 구간 {r[1]:+.2f} ~ {r[2]:+.2f}: {v(r)}'))
    L += ['', '## 설명용 (판정 아님)', '']
    for p in PLANTS:
        r = res[(p, 'val', 'nh4')]
        L.append(f'- 시드 {p} 환경 검증 40일 NH4: ' + ('판정 안 함' if r is None else f'차이 {r[0]:+.2f}, 구간 {r[1]:+.2f} ~ {r[2]:+.2f}: {v(r)}'))
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('run')
    o.add_argument('--part', type=int, required=True)
    o.add_argument('--nparts', type=int, default=6)
    for k in ('data', 'surrogate', 'plant1', 'plant2', 'out'):
        o.add_argument(f'--{k}', required=True)
    r = sub.add_parser('report')
    for k in ('out', 'md'):
        r.add_argument(f'--{k}', required=True)
    a = p.parse_args()
    run(a) if a.cmd == 'run' else report(a)


if __name__ == '__main__':
    main()
