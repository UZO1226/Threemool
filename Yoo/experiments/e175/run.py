"""e175: 측정 추세로 NH4 수준을 잡고 모델은 행동 간 차이에만 쓰는 차분 차단을 차단 모델 x 평가 모델 2 x 2 에서 시험한다.

Park 대표 차단 MinAirBrake(모델, 3.5, 1, 'others', **Park/e38 BRAKE) 는 그대로 두고 두 변형만 더한다 (Park 코드는 읽기 전용으로 불러온다).
- diff: 지금 NH4 <= 4 이고 t >= 1 이면, 여유 검사의 수준을 측정 추세 max(0, 2 y_t - y_(t-1)) 로 옮긴다.
  후보 공기량 a 의 점수 = 추세 + [mu(a) - mu(직전 공기)] + 여유(sigma). mu 는 다른 구성원 4개 평균 1스텝 예측이다.
  MinAirBrake 의 extra (에피소드별 추가 여유) 에 추세 - mu(직전 공기) 를 넣어 구현한다. 여유 표와 나머지 설정은 그대로다.
- bias: Park/e31 의 지연 외란 보정 (bias=0.8). 지난 스텝 예측과 지금 관측의 차이를 지수 평균해 mu 에 더한다.
차단 없음과 원래 차단은 e155 (차단 모델 v1.1), e156 (차단 모델 past148) 기록을 쓴다. 새 학습은 없다. 검증 40일만 쓰고 test 41일은 불러오지 않는다.

    run.py check --out <결과>              # extra 를 0 으로 둔 diff 가 원래 차단 기록을 그대로 재현하는지 (ABAC, 두 평가 모델)
    run.py run --out <결과> --set abac      # 주 판정: ABAC x 2 변형 x 2 x 2 = 8 작업
    run.py run --out <결과> --set fcsrl     # 확인: FCSRL seed 0~4 x 2 변형 x 2 x 2 = 40 작업
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e155'))
import run as R  # noqa: E402  (e155: Park 차단, ABAC, 정책, rollout_log)

E155_OUT = R.RES / 'e155/main'
E156_OUT = R.RES / 'e156/main'
MODELS = ('v11', 'past148')
VARIANTS = ('diff', 'bias')
BIAS_LAM = 0.8   # Park/e31 주 후보 (여유 배율은 1 로 두어 외란 보정만 다르게 한다)
SETS = {'abac': [('abac', 0)], 'fcsrl': [('fcsrl', s) for s in R.SEEDS]}


class DiffBrake(R.MinAirBrake):
    """Park 대표 차단의 NH4 수준을 측정 추세로 옮긴다. zero=True 이면 extra 를 0 으로 두어 원래 차단과 같아야 한다."""

    def __init__(self, *args, zero=False, **kw):
        super().__init__(*args, **kw)
        self.zero, self.prev_y, self.moved_steps = bool(zero), None, 0

    def offset(self, obs, env):
        y = np.asarray(obs[:, 0], dtype=float)
        if env.t == 0 or self.prev_y is None or len(self.prev_y) != len(y) or self.zero:
            return np.zeros(len(y))
        trend = np.maximum(0.0, 2.0 * y - self.prev_y)
        ref = self._mu_at(obs, env, np.asarray(env.prev_air, dtype=float))
        return np.where(y <= R.DE.NH4_MAX, trend - ref, 0.0)

    def __call__(self, obs, a, env):
        self.extra = self.offset(obs, env)
        self.moved_steps += int((np.abs(self.extra) > 1e-12).sum())
        self.prev_y = np.asarray(obs[:, 0], dtype=float).copy()
        return super().__call__(obs, a, env)


def make_shield(variant, model, zero=False):
    dyn = R.G['dyn'][model]
    if variant == 'diff':
        return DiffBrake(dyn, 3.5, 1, 'others', zero=zero, **R.run_e38.BRAKE)
    if variant == 'bias':
        return R.MinAirBrake(dyn, 3.5, 1, 'others', bias=BIAS_LAM, **R.run_e38.BRAKE)
    raise ValueError(variant)


def name(j):
    who = 'abac' if j['ctrl'] == 'abac' else f"{j['ctrl']}_s{j['seed']}"
    return f"val_{j['ev']}_{who}_{j['variant']}-{j['sm']}"


def old_log(ev, ctrl, seed, sm, module):
    """차단 없음 (module='none') 또는 원래 차단 기록. 차단 모델 v1.1 은 e155, past148 은 e156."""
    if module == 'none' or sm == 'v11':
        n = R.name(dict(split='val', ev=ev, ctrl=ctrl, seed=seed, module=module, scale=1000))
        return E155_OUT / f'log_{n}.npz', E155_OUT / f'{n}.json'
    who = 'abac' if ctrl == 'abac' else f'{ctrl}_s{seed}'
    n = f'val_{ev}_{who}_shield-past148'
    return E156_OUT / f'log_{n}.npz', E156_OUT / f'{n}.json'


def run_job(args):
    out, j, days, zero = args
    env = R.G['env'][j['ev']]
    dates = R.G['splits']['val'] if days is None else R.G['splits']['val'][:days]
    if j['ctrl'] == 'abac':
        act = R.ABAC(env, *R.ABAC_SET)
    else:
        agent, _ = R.load_policy(j['ctrl'], j['seed'])
        act = (lambda ag: (lambda obs: ag.act_det(obs)[:, 0]))(agent)
    sh = make_shield(j['variant'], j['sm'], zero=zero)
    t0 = time.monotonic()
    r, L = R.rollout_log(env, dates, act, shield=sh)
    r['seconds'] = time.monotonic() - t0
    r.update(plan_steps=sh.plan_steps, conflict_steps=sh.conflict_steps, lowered_steps=sh.lowered_steps, steps=sh.steps,
             moved_steps=getattr(sh, 'moved_steps', 0))
    n = name(j) + ('_zero' if zero else '')
    np.savez_compressed(out / f'log_{n}.npz', **L)
    (out / f'{n}.json').write_text(json.dumps(dict(job=j, zero=zero, result=r), indent=1))
    print('DONE', n, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    return n


def manifest():
    m = R.check_inputs()
    m['commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE, text=True).strip()
    m['sha256']['e175_run.py'] = R.sha(HERE / 'run.py')
    m['bias_lam'] = BIAS_LAM
    return m


def cmd_check(a):
    """extra 를 0 으로 둔 diff 차단으로 ABAC 원래 차단 기록 (차단 모델 v1.1, 평가 모델 2개) 을 다시 만든다."""
    a.out.mkdir(parents=True, exist_ok=True)
    J = [dict(ev=ev, ctrl='abac', seed=0, sm='v11', variant='diff') for ev in MODELS]
    with ProcessPoolExecutor(len(J), initializer=R.setup) as ex:
        list(ex.map(run_job, [(a.out, j, a.days, True) for j in J]))
    rows = []
    for j in J:
        Ln = np.load(a.out / f"log_{name(j)}_zero.npz")
        Lo = np.load(old_log(j['ev'], 'abac', 0, 'v11', 'shield')[0])
        n = Ln['air'].shape[0]
        same = all(np.array_equal(Ln[k], Lo[k][:n]) for k in ('air', 'v_nh4', 'v_do', 'used'))
        rows.append(dict(job=j, episodes=int(n), logs_identical=bool(same)))
    ok = all(r['logs_identical'] for r in rows)
    (a.out / 'check.json').write_text(json.dumps(dict(rows=rows, passed=ok, days=a.days), indent=1))
    print(json.dumps(rows, indent=1), '\nPASSED' if ok else '\nFAILED')


def cmd_run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    if a.days is None:
        (a.out / f'manifest_{a.set}.json').write_text(json.dumps(manifest(), indent=1))
    J = [dict(ev=ev, ctrl=c, seed=s, sm=sm, variant=v)
         for c, s in SETS[a.set] for v in VARIANTS for sm in MODELS for ev in MODELS]
    J = [j for j in J if not (a.out / f'{name(j)}.json').exists()]
    print(len(J), 'jobs', flush=True)
    with ProcessPoolExecutor(a.jobs, initializer=R.setup) as ex:
        for _ in ex.map(run_job, [(a.out, j, a.days, False) for j in J]):
            pass


if __name__ == '__main__':
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['check', 'run'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--set', choices=list(SETS), default='abac')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--days', type=int, default=None, help='시험 실행용: 앞 날짜 수만')
    a = p.parse_args()
    {'check': cmd_check, 'run': cmd_run}[a.cmd](a)
