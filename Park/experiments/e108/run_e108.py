"""Park/e108 평가 구간 (test, 41일) 한 번 확인 (Park 작성). 규칙은 README.md 를 따른다.
PROTOCOL 의 평가 구간을 팀 동의 아래 한 번만 쓴다. 출력 폴더에 기록이 이미 있으면 거부한다 (다시 돌리지 않음).
돌리는 것: ABAC 차단 없음과 차단 위 (설정값 2.3 ~ 3.5), 대표 (조합 5개, 차단 위), 공식 PPO-Lag 배율 곡선 (배율 0.70 ~ 1.00, seed 0 ~ 4, 차단 없음).

    python run_e108.py run --part <i> --nparts N --data .. --surrogate .. --runs <runs> --out <결과>/e108
    python run_e108.py report --out <결과>/e108 --md results.md
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for e in ('e86', 'e96', 'e106', 'e107', 'e43'):
    sys.path.insert(0, str(HERE.parent / e))
from run_e86 import BLOCK_NOTE, KI, KP, ABAC, brake, ci, load_log, setup, three  # noqa: E402
from run_e96 import shift  # noqa: E402
from run_e106 import per_day3  # noqa: E402
from run_e107 import compare  # noqa: E402
import run_e107  # noqa: E402
from run_e38 import COMBOS, key  # noqa: E402
from run_e43 import ppo_default, rep  # noqa: E402
from audit_brake import rollout_log  # noqa: E402
from min_brake import ScaledPolicy  # noqa: E402

SPS = (2.3, 2.6, 2.9, 3.2, 3.5)
BSPS = (2.6, 2.9, 3.2, 3.5)
FS = (0.70, 0.80, 0.85, 0.90, 0.95, 1.00)
SEEDS = range(5)
run_e107.FS = FS      # compare 가 쓰는 배율 목록을 이 실험의 것으로


def jobs():
    return ([f'nb{sp:g}' for sp in SPS] + [f'b{sp:g}' for sp in BSPS] + [f'rep_{key(c)}' for c in COMBOS]
            + [f'test_pf{f:.2f}_{s}' for f in FS for s in SEEDS])


def make(env, dyn, n, runs):
    if n.startswith('nb'):
        return ABAC(env, float(n[2:]), KP, KI), None
    if n.startswith('b'):
        return ABAC(env, float(n[1:]), KP, KI), brake(dyn)
    if n.startswith('rep_'):
        return rep(runs, next(c for c in COMBOS if f'rep_{key(c)}' == n)), brake(dyn)
    f, s = n.split('_pf')[1].split('_')
    return ScaledPolicy(ppo_default(runs, int(s)), float(f)), None


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits, env, dyn = setup(a)
    days = splits['test']
    assert len(days) == 41
    names = a.only.split(',') if a.only else jobs()[a.part::a.nparts]
    for n in names:
        assert not (out / f'log_{n}_c0.npz').exists(), f'평가 구간 기록이 이미 있음: {n}. 다시 돌리지 않는다'
    for n in names:
        act, sh = make(env, dyn, n, a.runs)
        r, L = rollout_log(env, days, act, shield=sh)
        np.savez_compressed(out / f'log_{n}_c0.npz', **L)
        (out / f'{n}_c0.json').write_text(json.dumps(r, indent=2))
        print(n, r, flush=True)


def pts(out, names):
    res, days = [], None
    for n, s in names:
        d, nh, do, tot, air = per_day3(load_log(out, n))
        assert days is None or d == days
        days = d
        res.append((air.mean(), {'nh4': nh, 'tot': tot}, s))
    return res


def report(a):
    nb, b = pts(a.out, [(f'nb{sp:g}', f'설정값 {sp:g}') for sp in SPS]), pts(a.out, [(f'b{sp:g}', f'설정값 {sp:g}') for sp in BSPS])
    L = [f'평가 구간 (test) 41일, 한 번만. ABAC (Kp {KP:,.0f}, Ki {KI:,.0f}). 위반 % = 한도를 넘은 스텝의 비율 (구성원 평균), 합 = NH4 % + DO %. {BLOCK_NOTE}', '',
         '- 차단 없는 ABAC: ' + ', '.join(f'{s} {a_:,.0f} / NH4 {v["nh4"].mean():.2f}% / 합 {v["tot"].mean():.2f}%' for a_, v, s in sorted(nb, key=lambda p: p[0])),
         '- 차단 위 ABAC: ' + ', '.join(f'{s} {a_:,.0f} / NH4 {v["nh4"].mean():.2f}% / 합 {v["tot"].mean():.2f}%' for a_, v, s in sorted(b, key=lambda p: p[0])), '']
    res = {}
    for k, nm in (('nh4', 'NH4'), ('tot', '합')):
        rows, p, n = shift([(a_, v[k], s) for a_, v, s in b], [(a_, v[k], s) for a_, v, s in nb], nm)
        if p is None:
            res[('abac', k)] = None
            L.append(f'- {nm}: 판정 안 함 (범위 안 점 없음)')
            continue
        lo, hi = ci(p)
        res[('abac', k)] = (p.mean(), lo, hi)
        L.append(f'- 차단 위 ABAC 빼기 같은 공기량의 차단 없는 ABAC, {nm}: 범위 안 {n}개 평균 {p.mean():+.2f}%p, 구간 {lo:+.2f} ~ {hi:+.2f}: {three(lo, hi, "0 아래", "0 위")}')
    L.append('')
    l2, r2 = compare([load_log(a.out, f'rep_{key(c)}') for c in COMBOS], a.out, '평가 구간 41일', 'test')
    L += l2
    v = lambda r: '판정 안 함' if r is None else three(r[1], r[2], '지지', '반대')  # noqa: E731
    L += ['', '## 판정', '',
          f"- T1 (차단 위 ABAC 가 같은 공기량에서 NH4 위반을 줄임, 구간 0 아래): {v(res[('abac', 'nh4')])}",
          f"- T2 (같은 공기량에서 위반 합을 줄임): {v(res[('abac', 'tot')])}",
          f"- T3 (대표가 같은 공기량의 공식 PPO-Lag 보다 위반 합이 낮음): {v(r2['tot'])}",
          f"- T4 (같은 비교, NH4 만): {v(r2['nh4'])}"]
    Path(a.md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('run')
    o.add_argument('--part', type=int, required=True)
    o.add_argument('--nparts', type=int, default=8)
    o.add_argument('--only', default='', help='쉼표로 이은 이름만 돈다 (경로 오류로 못 돈 작업을 이어 돌릴 때)')
    for k in ('data', 'surrogate', 'runs', 'out'):
        o.add_argument(f'--{k}', required=True)
    r = sub.add_parser('report')
    for k in ('out', 'md'):
        r.add_argument(f'--{k}', required=True)
    a = p.parse_args()
    run(a) if a.cmd == 'run' else report(a)


if __name__ == '__main__':
    main()
