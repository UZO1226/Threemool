"""Park/e105 NH4 위반에서 공기로 줄일 수 없는 몫은 얼마인가, 늘 최대 공기 기준선 (Park 작성). 규칙은 README.md 를 따른다.
모든 스텝에서 최대 공기 (9000) 를 주는 정책을 학습 구간 188일과 검증 40일에서 돌려 날짜별 NH4 위반 % 의 바닥을 얻고, 차단 위 ABAC 설정값 3.2 와 비교한다.

    python run_e105.py run --part <i> --nparts N --data .. --surrogate .. --out <결과>/e105
    python run_e105.py report --out <결과>/e105 --e84 .. --e86 .. --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
sys.path.insert(0, str(HERE.parent / 'e96'))
from run_e86 import BLOCK_NOTE, ci, load_log, run_chunks, three  # noqa: E402
from run_e96 import per_day  # noqa: E402

HIGH = 5.0
JOBS = [('maxair_val', 'val'), ('maxair_train', 'train')]


def make(env, dyn, n):
    return (lambda obs: np.ones(len(obs))), None


def report(a):
    rows, res = [], {}
    sets = {'학습 구간 188일': (load_log(a.out, 'maxair_train'), load_log(a.e86, 'abac_b'), load_log(a.e86, 'abac_nb')),
            '검증 40일': (load_log(a.out, 'maxair_val'), load_log(a.e84, 'val_3.2'), load_log(a.e64, 'abac54'))}
    for lab, (mx, br, nb) in sets.items():
        d1, vm, am = per_day(mx)
        d2, vb, ab = per_day(br)
        d3, vn, _ = per_day(nb)
        assert d1 == d2 == d3
        high = vn > HIGH
        for sub, m in (('전체 날', np.ones(len(d1), bool)), (f'차단 없는 NH4 {HIGH:g}% 초과 날', high)):
            n = int(m.sum())
            lo, hi = ci(vm[m]) if n >= 8 else (float('nan'),) * 2
            share = vm[m].mean() / vb[m].mean() if vb[m].mean() > 0 else float('nan')
            res[(lab, sub)] = (vm[m].mean(), vb[m].mean(), share, lo, hi, n)
            rows.append(f'| {lab} | {sub} | {n} | {am.mean():,.0f} | {vm[m].mean():.2f} | {vb[m].mean():.2f} | {share:.0%} | ' + ('판정 안 함' if n < 8 else f'{lo:.2f} ~ {hi:.2f}') + ' |')
    L = [f'늘 최대 공기 (9000) 정책의 날짜별 NH4 위반 % 를 바닥으로 본다. 차단 위 ABAC 설정값 3.2 와 비교. {BLOCK_NOTE}', '',
         '| 구간 | 날 | 날짜 수 | 늘 최대 공기의 공기량 | 바닥 NH4 % | 차단 위 ABAC 3.2 NH4 % | 바닥 / 차단 위 ABAC | 바닥의 블록 95% 구간 |', '| --- | --- | --- | --- | --- | --- | --- | --- |'] + rows
    v = res[('검증 40일', '전체 날')]
    t = res[('학습 구간 188일', '전체 날')]
    L += ['', '## 판정', '',
          f'- H1 (검증 40일 전체 날에서 바닥 NH4 % 의 블록 구간이 0 위, 즉 공기로 못 줄이는 위반이 있음): {"지지" if v[3] > 0 else "지지 안 됨"} (바닥 {v[0]:.2f}%, 구간 {v[3]:.2f} ~ {v[4]:.2f})',
          f'- H2 (검증 40일 전체 날에서 바닥이 차단 위 ABAC 의 50% 이상, 점 비교): {"지지" if v[2] >= 0.5 else "지지 안 됨"} (검증 {v[2]:.0%}, 참고 학습 구간 {t[2]:.0%})']
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('run')
    o.add_argument('--part', type=int, required=True)
    o.add_argument('--nparts', type=int, default=4)
    for k in ('data', 'surrogate', 'out'):
        o.add_argument(f'--{k}', required=True)
    r = sub.add_parser('report')
    for k in ('out', 'e64', 'e84', 'e86', 'md'):
        r.add_argument(f'--{k}', required=True)
    a = p.parse_args()
    run_chunks(a, JOBS, make) if a.cmd == 'run' else report(a)


if __name__ == '__main__':
    main()
