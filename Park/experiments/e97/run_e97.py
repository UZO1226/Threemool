"""Park/e97 다른 ABAC 설정값에서의 차단의 몫, 학습 구간 188일 날짜 블록 (Park 작성). 규칙은 README.md 를 따른다.
차단 없는 ABAC (설정값 2.6, 3.5) 를 학습 구간 188일에서 돌리고, Park/e87 의 차단 위 ABAC (ab2.6, ab3.5) 와 날짜마다 짝지어 하루 비용과 공기량 차이의 블록 95% 구간을 낸다.

    python run_e97.py run --part <i> --nparts 8 --data .. --surrogate .. --out <결과>/e97
    python run_e97.py report --out <결과>/e97 --e87 <결과>/e87 --md results.md
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
from run_e86 import BLOCK_NOTE, KI, KP, ABAC, ci, daily, load_log, run_chunks, three  # noqa: E402

SPS = (2.6, 3.5)


def make(env, dyn, n):
    return ABAC(env, float(n[4:]), KP, KI), None


def report(a):
    L = [f'학습 구간 188일 x 구성원 5개. ABAC (Kp {KP:,.0f}, Ki {KI:,.0f}) 에 대표 차단을 씌운 것 (Park/e87) 빼기 씌우지 않은 것. {BLOCK_NOTE}', '',
         '| 설정값 | 차단 없음 공기량 / 비용 | 차단 공기량 / 비용 | 공기량 차이 (블록 95% 구간) | 하루 비용 차이 | 블록 95% 구간 | 차단이 나은 날 / 같은 날 / 나쁜 날 | 판정 |',
         '| --- | --- | --- | --- | --- | --- | --- | --- |']
    R = {}
    for sp in SPS:
        d0, c0, a0 = daily([load_log(a.out, f'abnb{sp:g}')])
        d1, c1, a1 = daily([load_log(a.e87, f'ab{sp:g}')])
        assert d0 == d1
        dc, da = c1 - c0, a1 - a0
        lo, hi = ci(dc)
        alo, ahi = ci(da)
        R[sp] = (dc.mean(), lo, hi)
        L.append(f'| {sp:g} | {a0.mean():,.0f} / {c0.mean():.3f} | {a1.mean():,.0f} / {c1.mean():.3f} | {da.mean():+,.0f} ({alo:+,.0f} ~ {ahi:+,.0f}) | {dc.mean():+.3f} | {lo:+.3f} ~ {hi:+.3f} | '
                 f'{(dc < 0).sum()} / {(dc == 0).sum()} / {(dc > 0).sum()} | {three(lo, hi)} |')
    L += ['', '## 판정', '']
    for tag, sp in (('H1', 2.6), ('H2', 3.5)):
        m, lo, hi = R[sp]
        L.append(f'- {tag} (설정값 {sp:g} 에서 차단이 하루 비용을 낮추는가, 블록 구간이 0 아래): 차이 {m:+.3f}, 구간 {lo:+.3f} ~ {hi:+.3f}: {three(lo, hi)}')
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('run')
    o.add_argument('--part', type=int, required=True)
    o.add_argument('--nparts', type=int, default=8)
    for k in ('data', 'surrogate', 'out'):
        o.add_argument(f'--{k}', required=True)
    r = sub.add_parser('report')
    for k in ('out', 'e87', 'md'):
        r.add_argument(f'--{k}', required=True)
    a = p.parse_args()
    run_chunks(a, [(f'abnb{sp:g}', 'train') for sp in SPS], make) if a.cmd == 'run' else report(a)


if __name__ == '__main__':
    main()
