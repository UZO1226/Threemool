"""Park/e96 날짜 블록 크기에 대한 판정의 민감도 (Park 작성). 규칙은 README.md 를 따른다.
새 평가 없이 Park/e82 (검증, 대표 대 차단 위 예측 제어), Park/e83 (학습 구간 마지막 40일, 같은 비교), Park/e86 (188일, 차단의 몫) 의 스텝 기록으로
이어진 3일, 5일, 10일 블록 다시 뽑기 구간을 다시 내고 세 갈래 판정이 바뀌는지 본다.

    python run_e96.py report --e44 <결과>/e44 --e82 <결과>/e82 --e83 <결과>/e83 --e86 <결과>/e86 --md results.md
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e86'))
from run_e86 import daily, load_log, three  # noqa: E402
from run_e38 import COMBOS, key  # noqa: E402

BLOCKS = (3, 5, 10)
NBOOT, SEED = 10000, 0


def block_ci(diff, block):
    """Park/e49 의 원형 이동 블록 다시 뽑기와 같고 블록 길이만 바꾼다."""
    rng = np.random.default_rng(SEED)
    n = len(diff)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(NBOOT, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(NBOOT, -1)[:, :n] % n
    m = diff[idx].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def diffs(a):
    _, rv, _ = daily([load_log(a.e44, key(c)) for c in COMBOS])
    _, mv, _ = daily([load_log(a.e82, 'mpc12')])
    _, rt, _ = daily([load_log(a.e83, f'rep_{key(c)}') for c in COMBOS])
    _, mt, _ = daily([load_log(a.e83, 'mpc12')])
    _, c0, _ = daily([load_log(a.e86, 'abac_nb')])
    _, c1, _ = daily([load_log(a.e86, 'abac_b')])
    return {'e82': ('대표 대 차단 위 예측 제어 기본, 검증 40일 (Park/e82 H1, 예측 제어 빼기 대표)', mv - rv),
            'e83': ('같은 비교, 학습 구간 마지막 40일 (Park/e83 H1)', mt - rt),
            'e86': ('ABAC 에서 차단의 몫, 학습 구간 188일 (Park/e86 H2, 차단 빼기 없음)', c1 - c0)}


def report(a):
    D = diffs(a)
    L = [f'이어진 블록 길이 {", ".join(map(str, BLOCKS))}일, 원형 이동 블록 다시 뽑기 {NBOOT:,}번 (seed {SEED}), 95% 백분위. 차이와 날짜는 원래 실험과 같다.', '',
         '| 비교 | 평균 | ' + ' | '.join(f'{b}일 블록 구간 (판정)' for b in BLOCKS) + ' |', '| --- | --- | ' + ' | '.join('---' for _ in BLOCKS) + ' |']
    V = {}
    for k, (label, d) in D.items():
        cells = []
        for b in BLOCKS:
            lo, hi = block_ci(d, b)
            V[(k, b)] = three(lo, hi, '0 아래', '0 위')
            cells.append(f'{lo:+.3f} ~ {hi:+.3f} ({V[(k, b)]})')
        L.append(f'| {label} | {d.mean():+.3f} | ' + ' | '.join(cells) + ' |')
    same = lambda k: all(V[(k, b)] == V[(k, 5)] for b in BLOCKS)  # noqa: E731
    L += ['', '## 판정', '',
          f"- H1 (Park/e86 의 차단의 몫이 3일, 10일 블록에서도 0 아래인가): {'지지' if V[('e86', 3)] == V[('e86', 10)] == '0 아래' else '지지 안 됨'}",
          f"- H2 (Park/e82, e83 의 \"차이 없음\" 이 3일, 10일 블록에서도 그대로인가): e82 {'그대로' if same('e82') else '바뀜'}, e83 {'그대로' if same('e83') else '바뀜'}: {'지지' if same('e82') and same('e83') else '지지 안 됨'}"]
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report')
    for k in ('e44', 'e82', 'e83', 'e86', 'md'):
        r.add_argument(f'--{k}', required=True)
    report(p.parse_args())


if __name__ == '__main__':
    main()
