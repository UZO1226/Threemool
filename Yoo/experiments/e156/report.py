"""e156 집계: 사전 등록 규칙 (README) 그대로 표와 판정을 만든다.

    report.py --out <e156 결과> --md results.md --json summary.json
차단 없음과 차단 모델 v1.1 은 e155 기록, 차단 모델 past148 은 e156 기록을 읽는다.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# e156 run.py 는 안에서 e155 run.py 를 'run' 이름으로 불러오므로, 이름이 겹치지 않게 다른 이름으로 읽는다
_spec = importlib.util.spec_from_file_location('e156_run', HERE / 'run.py')
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

R = E.R
LABEL = {'abac': 'ABAC', 'ppo': 'PPO-Lag', 'fcsrl': 'FCSRL', 'fcsrl_actor': 'FCSRL + Actor 보정'}
ARMS = ('none', 'shield-v11', 'shield-past148')
ARM_LABEL = {'none': '없음', 'shield-v11': '차단 (v1.1 모델)', 'shield-past148': '차단 (past148 모델)'}
CTRL_KEYS = ('abac',) + R.METHODS


def seeds_of(ctrl):
    return (0,) if ctrl == 'abac' else R.SEEDS


def path(out, ev, ctrl, seed, arm, kind):
    """kind 'json' 또는 'npz'. arm 에 따라 e155 또는 e156 기록."""
    if arm == 'shield-past148':
        n = E.name(dict(ev=ev, ctrl=ctrl, seed=seed, sm='past148'))
        base = out
    else:
        n = E.e155_name(ev, ctrl, seed, 'none' if arm == 'none' else 'shield')
        base = E.E155_OUT
    return base / (f'log_{n}.npz' if kind == 'npz' else f'{n}.json')


def daily(out, ev, ctrl, arm):
    gs = [dict(np.load(path(out, ev, ctrl, s, arm, 'npz'))) for s in seeds_of(ctrl)]
    days, c = R.series(gs, 'cost')
    _, a = R.series(gs, 'air')
    return days, c, a


def compare(out, ev, ctrl, arm_a, arm_b):
    da, ca, aa = daily(out, ev, ctrl, arm_a)
    db, cb, ab = daily(out, ev, ctrl, arm_b)
    assert da == db and len(da) == 40
    dc, dair = ca - cb, aa - ab
    clo, chi = R.block_ci(dc, np.random.default_rng(0))
    alo, ahi = R.block_ci(dair, np.random.default_rng(0))
    return dict(n=len(dc), cost=float(dc.mean()), cost_ci=(float(clo), float(chi)), air=float(dair.mean()), air_ci=(float(alo), float(ahi)),
                better=int((dc < 0).sum()), same=int((dc == 0).sum()), worse=int((dc > 0).sum()))


def three_way(c):
    lo, hi = c['cost_ci']
    return '아래' if hi < 0 else ('위' if lo > 0 else '0 포함')


def fmt(c):
    return (f"{c['cost']:+.3f} | {c['cost_ci'][0]:+.3f} ~ {c['cost_ci'][1]:+.3f} | {c['air']:+,.0f} | "
            f"{c['air_ci'][0]:+,.0f} ~ {c['air_ci'][1]:+,.0f} | {c['better']} / {c['same']} / {c['worse']}")


def mean_row(out, ev, ctrl, arm):
    rs = [json.loads(path(out, ev, ctrl, s, arm, 'json').read_text())['result'] for s in seeds_of(ctrl)]
    g = lambda k: float(np.mean([r.get(k, 0.0) for r in rs]))  # noqa: E731
    low = float(np.mean([100 * r['lowered_steps'] / r['steps'] if r.get('steps') else 0.0 for r in rs]))
    return dict(air=g('air_m3'), cost=g('cost'), nh4=g('nh4_viol_pct'), do=g('do_viol_pct'), used=g('intervention_pct'), lowered=low)


CMP_HEAD = ['| 비교 | 날 수 | 하루 비용 차이 | 블록 95% 구간 | 공기량 차이 | 공기량 블록 95% 구간 | 나은 날 / 같은 날 / 나쁜 날 |',
            '| --- | --- | --- | --- | --- | --- | --- |']


def main(a):
    out = a.out
    S, L = {}, ['# e156 결과', '', '대리 환경 결과이며 현장 성능이 아니다. 검증 40일만 썼고 test 41일은 불러오지 않았다. 판정 규칙은 [README](README.md).', '']
    chk = json.loads((out.parent / 'check' / 'check.json').read_text())
    L += ['## 사전 검사', '', f"- 차단 모델 v1.1 재실행과 e155 기록 (ABAC, PPO-Lag seed 0, 평가 모델 2개) 의 스텝 기록 배열 일치: "
          f"{sum(r['logs_identical'] for r in chk['rows'])}/{len(chk['rows'])} -> {'통과' if chk['passed'] else '실패'}"]
    S['check_passed'] = chk['passed']
    n_new = len([p for p in out.glob('val_*_shield-past148.json')])
    L += [f'- 차단 모델 past148 작업: {n_new}/32', '']
    assert chk['passed'] and n_new == 32

    L += ['## 조건별 평균 (seed 평균, 구성원 5개, 검증 40일)', '',
          '| 평가 모델 | 제어기 | 차단 | 공기량 m³/23.75h | 하루 비용 | NH4 위반 % | DO 위반 % | 개입 % | 내린 스텝 % |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    S['means'] = {}
    for ev in E.EVALS:
        for c in CTRL_KEYS:
            for arm in ARMS:
                m = mean_row(out, ev, c, arm)
                S['means'][f'{ev}_{c}_{arm}'] = m
                L.append(f"| {ev} | {LABEL[c]} | {ARM_LABEL[arm]} | {m['air']:,.0f} | {m['cost']:.3f} | {m['nh4']:.2f} | {m['do']:.2f} | {m['used']:.2f} | {m['lowered']:.2f} |")

    tests = {'H1': ('past148', 'shield-past148', 'none'), 'H2': ('past148', 'shield-past148', 'shield-v11'), 'H3': ('v11', 'shield-past148', 'none')}
    desc = {'H1': '평가 past148, 차단 (past148 모델) 빼기 없음', 'H2': '평가 past148, 차단 (past148 모델) 빼기 차단 (v1.1 모델)',
            'H3': '평가 v11, 차단 (past148 모델) 빼기 없음'}
    S['tests'] = {}
    for h, (ev, arm_a, arm_b) in tests.items():
        L += ['', f'## {h}: {desc[h]}', ''] + CMP_HEAD
        S['tests'][h] = {}
        for c in CTRL_KEYS:
            cm = compare(out, ev, c, arm_a, arm_b)
            cm['three_way'] = three_way(cm)
            S['tests'][h][c] = cm
            L.append(f"| {LABEL[c]} | {cm['n']} | {fmt(cm)} |")
    # 참고: e155 와 같은 대조 (평가 v11, 차단 v1.1 빼기 없음, 평가 past148 차단 v1.1 빼기 없음)
    L += ['', '## 참고: e155 의 대조 (차단 모델 v1.1)', ''] + CMP_HEAD
    S['reference'] = {}
    for ev in E.EVALS:
        for c in CTRL_KEYS:
            cm = compare(out, ev, c, 'shield-v11', 'none')
            S['reference'][f'{ev}_{c}'] = cm
            L.append(f"| 평가 {ev} {LABEL[c]} 차단 (v1.1 모델) 빼기 없음 | {cm['n']} | {fmt(cm)} |")

    T = S['tests']
    h1 = T['H1']['abac']['cost_ci'][1] < 0
    h2 = T['H2']['abac']['cost_ci'][1] < 0
    h3 = {'아래': '어긋나도 몫이 남음', '0 포함': '어긋나면 몫이 사라짐', '위': '어긋나면 해로움'}[T['H3']['abac']['three_way']]
    conf = {h: [T[h][m]['three_way'] for m in R.METHODS] for h in T}
    if h1 and h2:
        outcome = '차단의 몫은 차단 모델이 평가 세계와 맞을 때 생긴다. e155 H4 의 소실은 모델 어긋남 때문이다'
    elif not h1:
        outcome = 'past148 세계에서는 맞는 모델로도 ABAC 차단 몫이 확인되지 않는다. 순환 구조를 주 한계로 유지한다'
    else:
        outcome = '차단의 몫은 생기지만 모델 일치의 몫은 가르지 못했다'
    S['verdict'] = dict(H1=h1, H2=h2, H3=h3, confirm=conf, outcome=outcome)
    L += ['', '## 판정', '',
          f"- H1 (평가 past148, ABAC, 맞는 모델 차단의 몫): **{'지지' if h1 else '미지지'}** ({three_way(T['H1']['abac'])})",
          f"- H2 (평가 past148, ABAC, 모델 일치의 몫): **{'지지' if h2 else '미지지'}** ({three_way(T['H2']['abac'])})",
          f"- H3 (평가 v11, ABAC, 반대 방향 어긋남): **{h3}**",
          '- 확인 (학습 정책 세 방법, 구간 세 갈래): ' + '; '.join(f"{h} " + ', '.join(f"{LABEL[m]} {v}" for m, v in zip(R.METHODS, conf[h])) for h in conf),
          f'- 사전 규칙의 처리: {outcome}']
    from components import component_report
    S['e186_components'], component_lines = component_report(out, path, E)
    L.extend(component_lines)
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
