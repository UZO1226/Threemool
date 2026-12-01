"""Park/e98 대표 대 다시 고른 ABAC, 학습 구간 마지막 40일 날짜 블록 (Park 작성). 규칙은 README.md 를 따른다.
새 평가 없이 대표 (Park/e83 스텝 기록, 묶음 5개) 와 차단 없는 ABAC (Park/e54 가 학습 구간 마지막 40일 대표 공기량에 맞춰 고른 설정값 3.2, Park/e86 의 188일 기록에서
마지막 40일만 뽑음) 를 날짜마다 짝지어 하루 비용과 공기량 차이의 블록 95% 구간을 낸다.

    python run_e98.py report --e83 <결과>/e83 --e86 <결과>/e86 --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
from run_e86 import BLOCK_NOTE, ci, daily, load_log, three  # noqa: E402
from run_e38 import COMBOS, key  # noqa: E402


def report(a):
    dr, rc, ra = daily([load_log(a.e83, f'rep_{key(c)}') for c in COMBOS])
    da_, ac, aa = daily([load_log(a.e86, 'abac_nb')])
    idx = np.array([da_.index(d) for d in dr])
    ac, aa = ac[idx], aa[idx]
    dc, dair = rc - ac, ra - aa
    lo, hi = ci(dc)
    alo, ahi = ci(dair)
    L = [f'학습 구간 마지막 40일 ({dr[0]} ~ {dr[-1]}) x 구성원 5개. 대표는 묶음 5개 평균 (Park/e83), ABAC 는 Park/e86 의 188일 기록에서 같은 날만 뽑음. {BLOCK_NOTE}', '',
         '| 방법 | 공기량 | 하루 비용 |', '| --- | --- | --- |',
         f'| 대표 | {ra.mean():,.0f} | {rc.mean():.3f} |', f'| 다시 고른 ABAC (설정값 3.2, Kp 4,000, Ki 1,600, 차단 없음) | {aa.mean():,.0f} | {ac.mean():.3f} |', '',
         '| 차이 (대표 빼기 ABAC) | 평균 | 블록 95% 구간 | 대표가 나은 날 / 같은 날 / 나쁜 날 |', '| --- | --- | --- | --- |',
         f'| 하루 비용 | {dc.mean():+.3f} | {lo:+.3f} ~ {hi:+.3f} | {(dc < 0).sum()} / {(dc == 0).sum()} / {(dc > 0).sum()} |',
         f'| 하루 공기량 | {dair.mean():+,.0f} ({dair.mean() / aa.mean() * 100:+.1f}%) | {alo:+,.0f} ~ {ahi:+,.0f} | {(dair < 0).sum()} / {(dair == 0).sum()} / {(dair > 0).sum()} |',
         '', '## 판정', '',
         f'- H1 (학습 구간 마지막 40일에서 대표가 다시 고른 ABAC 보다 하루 비용이 낮은가, 블록 구간이 0 아래): 차이 {dc.mean():+.3f}, 구간 {lo:+.3f} ~ {hi:+.3f}: {three(lo, hi)}',
         f'- 참고 (판정 없음, 공기량): 차이 {dair.mean():+,.0f}, 구간 {alo:+,.0f} ~ {ahi:+,.0f}']
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report')
    for k in ('e83', 'e86', 'md'):
        r.add_argument(f'--{k}', required=True)
    report(p.parse_args())


if __name__ == '__main__':
    main()
