"""e175 집계: 사전 등록 규칙 (README) 그대로 표와 판정을 만든다.

    report.py --out <e175 결과> --md results.md --json summary.json
차단 없음과 원래 차단은 e155, e156 기록, 차분 차단과 bias 차단은 e175 기록을 읽는다.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# e175 run.py 는 안에서 e155 run.py 를 'run' 이름으로 불러오므로, 이름이 겹치지 않게 다른 이름으로 읽는다
_spec = importlib.util.spec_from_file_location('e175_run', HERE / 'run.py')
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

R = E.R
ARMS = ('none', 'shield', 'diff', 'bias')
ARM_LABEL = {'none': '차단 없음', 'shield': '원래 차단', 'diff': '차분 차단', 'bias': '외란 보정 차단'}
CTRL_LABEL = {'abac': 'ABAC', 'fcsrl': 'FCSRL'}
NONINF = 0.30


def seeds_of(ctrl):
    return (0,) if ctrl == 'abac' else R.SEEDS


def path(out, ev, sm, ctrl, seed, arm, kind):
    if arm in ('none', 'shield'):
        npz, js = E.old_log(ev, ctrl, seed, sm, arm)
    else:
        n = E.name(dict(ev=ev, ctrl=ctrl, seed=seed, sm=sm, variant=arm))
        npz, js = out / f'log_{n}.npz', out / f'{n}.json'
    return npz if kind == 'npz' else js


def daily(out, ev, sm, ctrl, arm):
    gs = [dict(np.load(path(out, ev, sm, ctrl, s, arm, 'npz'))) for s in seeds_of(ctrl)]
    days, c = R.series(gs, 'cost')
    _, a = R.series(gs, 'air')
    return days, c, a


def compare(out, ev, sm, ctrl, arm_a, arm_b):
    da, ca, aa = daily(out, ev, sm, ctrl, arm_a)
    db, cb, ab = daily(out, ev, sm, ctrl, arm_b)
    assert da == db and len(da) == 40
    dc, dair = ca - cb, aa - ab
    clo, chi = R.block_ci(dc, np.random.default_rng(0))
    alo, ahi = R.block_ci(dair, np.random.default_rng(0))
    return dict(n=len(dc), cost=float(dc.mean()), cost_ci=(float(clo), float(chi)), air=float(dair.mean()),
                air_ci=(float(alo), float(ahi)), better=int((dc < 0).sum()), same=int((dc == 0).sum()), worse=int((dc > 0).sum()))


def three_way(c):
    lo, hi = c['cost_ci']
    return '아래' if hi < 0 else ('위' if lo > 0 else '0 포함')


def fmt(c):
    return (f"{c['cost']:+.3f} | {c['cost_ci'][0]:+.3f} ~ {c['cost_ci'][1]:+.3f} | {c['air']:+,.0f} | "
            f"{c['air_ci'][0]:+,.0f} ~ {c['air_ci'][1]:+,.0f} | {c['better']} / {c['same']} / {c['worse']}")


def mean_row(out, ev, sm, ctrl, arm):
    rs = [json.loads(path(out, ev, sm, ctrl, s, arm, 'json').read_text())['result'] for s in seeds_of(ctrl)]
    g = lambda k: float(np.mean([r.get(k, 0.0) for r in rs]))  # noqa: E731
    moved = float(np.mean([100 * r.get('moved_steps', 0) / r['steps'] if r.get('steps') else 0.0 for r in rs]))
    return dict(air=g('air_m3'), cost=g('cost'), nh4=g('nh4_viol_pct'), do=g('do_viol_pct'), used=g('intervention_pct'), moved=moved)


CMP_HEAD = ['| 비교 | 날 수 | 하루 비용 차이 | 블록 95% 구간 | 공기량 차이 | 공기량 블록 95% 구간 | 나은 날 / 같은 날 / 나쁜 날 |',
            '| --- | --- | --- | --- | --- | --- | --- |']
CELLS = [(ev, sm) for sm in E.MODELS for ev in E.MODELS]
MISMATCH = [(ev, sm) for ev, sm in CELLS if ev != sm]
MATCH = [(ev, sm) for ev, sm in CELLS if ev == sm]


def cell(ev, sm):
    return f'차단 {sm}, 평가 {ev}'


def available(out, ctrl):
    return all(path(out, ev, sm, ctrl, s, arm, 'json').exists() for ev, sm in CELLS for s in seeds_of(ctrl) for arm in ('diff', 'bias'))


def main(a):
    out = a.out
    S, L = {}, ['# e175 결과', '', '대리 환경 결과이며 현장 성능이 아니다. 검증 40일만 썼고 test 41일은 불러오지 않았다. 판정 규칙은 [README](README.md).', '']
    chk = json.loads((out.parent / 'check' / 'check.json').read_text())
    L += ['## 사전 검사', '', f"- extra 0 차분 차단과 원래 차단 기록의 스텝 배열 일치 (앞 {chk['days']}일, 평가 모델 2개): "
          f"{sum(r['logs_identical'] for r in chk['rows'])}/{len(chk['rows'])} -> {'통과' if chk['passed'] else '실패'}", '']
    assert chk['passed']
    ctrls = [c for c in ('abac', 'fcsrl') if available(out, c)]
    assert 'abac' in ctrls
    S['check_passed'], S['controllers'] = chk['passed'], ctrls

    L += ['## 조건별 평균 (구성원 5개, 검증 40일, FCSRL 은 seed 평균)', '',
          '| 제어기 | 차단 모델 | 평가 모델 | 차단 | 공기량 m³/23.75h | 하루 비용 | NH4 위반 % | DO 위반 % | 개입 % | 차분 보정 스텝 % |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    S['means'] = {}
    for c in ctrls:
        for ev, sm in CELLS:
            for arm in ARMS:
                m = mean_row(out, ev, sm, c, arm)
                S['means'][f'{c}_{sm}_{ev}_{arm}'] = m
                L.append(f"| {CTRL_LABEL[c]} | {sm} | {ev} | {ARM_LABEL[arm]} | {m['air']:,.0f} | {m['cost']:.3f} | {m['nh4']:.2f} | {m['do']:.2f} | {m['used']:.2f} | {m['moved']:.1f} |")

    tests = {'H1': (MISMATCH, 'diff', 'none'), 'H2': (MISMATCH, 'diff', 'shield'), 'H3': (MATCH, 'diff', 'shield'),
             'H4': (MISMATCH, 'diff', 'bias'), 'ref_shield': (CELLS, 'shield', 'none'), 'ref_bias': (CELLS, 'bias', 'none')}
    desc = {'H1': '어긋난 칸, 차분 차단 빼기 차단 없음', 'H2': '어긋난 칸, 차분 차단 빼기 원래 차단',
            'H3': '맞는 칸, 차분 차단 빼기 원래 차단 (비열등 한계 +0.30)', 'H4': '어긋난 칸, 차분 차단 빼기 외란 보정 차단',
            'ref_shield': '참고: 원래 차단 빼기 차단 없음', 'ref_bias': '참고: 외란 보정 차단 빼기 차단 없음'}
    S['tests'] = {}
    for h, (cells, arm_a, arm_b) in tests.items():
        L += ['', f'## {h}: {desc[h]}', ''] + CMP_HEAD
        S['tests'][h] = {}
        for c in ctrls:
            for ev, sm in cells:
                cm = compare(out, ev, sm, c, arm_a, arm_b)
                cm['three_way'] = three_way(cm)
                S['tests'][h][f'{c}_{sm}_{ev}'] = cm
                L.append(f"| {CTRL_LABEL[c]}, {cell(ev, sm)} | {cm['n']} | {fmt(cm)} |")

    T = S['tests']
    k = lambda h, ev, sm: T[h][f'abac_{sm}_{ev}']  # noqa: E731
    h1 = all(k('H1', ev, sm)['cost_ci'][1] < 0 for ev, sm in MISMATCH)
    h2 = {cell(ev, sm): k('H2', ev, sm)['three_way'] for ev, sm in MISMATCH}
    h3 = all(k('H3', ev, sm)['cost_ci'][1] < NONINF for ev, sm in MATCH)
    h4 = all(k('H4', ev, sm)['cost_ci'][1] < 0 for ev, sm in MISMATCH)
    h4w = {cell(ev, sm): k('H4', ev, sm)['three_way'] for ev, sm in MISMATCH}
    conf = {}
    if 'fcsrl' in ctrls:
        conf = {h: {cell(ev, sm): T[h][f'fcsrl_{sm}_{ev}']['three_way'] for ev, sm in (MATCH if h == 'H3' else MISMATCH)}
                for h in ('H1', 'H2', 'H3', 'H4')}
    if h1 and h3 and h4:
        outcome = '측정 추세 고정 차분 차단은 차단 모델이 어긋나도 차단 몫을 유지하고, 맞는 모델에서 비열등이며, 지연 외란 보정보다 낫다'
    elif h1 and h3:
        outcome = '차분 차단은 어긋남에도 차단 몫을 유지하고 맞는 모델에서 비열등이나, 지연 외란 보정과의 차이는 확인되지 않았다 (방법의 새로움은 주장하지 않는다)'
    elif h1:
        outcome = '차분 차단은 어긋남에도 차단 몫을 유지하지만 맞는 모델에서 손해를 본다 (맞교환)'
    else:
        outcome = '측정 추세 고정으로는 모델 어긋남의 손실을 막지 못했다. 이 갈래를 닫는다'
    S['verdict'] = dict(H1=h1, H2=h2, H3=h3, H4=h4, H4_three_way=h4w, confirm=conf, outcome=outcome)
    L += ['', '## 판정 (ABAC)', '',
          f"- H1 (어긋난 두 칸에서 차단 없음보다 낮음): **{'지지' if h1 else '미지지'}** ("
          + ', '.join(f"{cell(ev, sm)} {three_way(k('H1', ev, sm))}" for ev, sm in MISMATCH) + ')',
          '- H2 (어긋난 칸, 원래 차단 대비): ' + ', '.join(f'{x} {v}' for x, v in h2.items()),
          f"- H3 (맞는 칸 비열등, 상한 < +0.30): **{'지지' if h3 else '미지지'}** ("
          + ', '.join(f"{cell(ev, sm)} 상한 {k('H3', ev, sm)['cost_ci'][1]:+.3f}" for ev, sm in MATCH) + ')',
          f"- H4 (어긋난 두 칸에서 외란 보정보다 낮음): **{'지지' if h4 else '미지지'}** (" + ', '.join(f'{x} {v}' for x, v in h4w.items()) + ')']
    if conf:
        L.append('- 확인 (FCSRL seed 0~4, 세 갈래): ' + '; '.join(f'{h} ' + ', '.join(f'{x} {v}' for x, v in d.items()) for h, d in conf.items()))
    L.append(f'- 사전 규칙의 처리: {outcome}')
    S['test_evaluated'] = False
    Path(a.md).write_text('\n'.join(L) + '\n')
    Path(a.json).write_text(json.dumps(S, indent=1, ensure_ascii=False) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--md', default='results.md')
    p.add_argument('--json', default='summary.json')
    main(p.parse_args())
