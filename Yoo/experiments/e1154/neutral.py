"""이전 감량이 없는 상태에서 판단용 모형의 감량 대가를 복원한다."""
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1153'))
import excluded

ROOT = excluded.ROOT
OUT = Path(os.getenv('E1154_OUT', ROOT / 'e1154'))
TABLES = Path(os.getenv('E1154_TABLES', HERE))
FITS = excluded.FITS
ARMS = ('old', 'excluded', 'level')


def evaluate(fold, fit):
    base = excluded.base
    forecast = excluded.forecast
    dates, _, train, held = forecast.split(fold)
    days = dates[held]
    env, floor, fb = base.setup()
    models = [[base.REF.load_dynamics(env, seed)[0] for seed in base.OLD],
              [excluded.load_model(env, fold, seed) for seed in base.OLD]]
    env.dyn, digest = base.previous.dynamics(env, fit)
    cal = forecast.Calendar(env, dates[train])
    obs = env.reset([(d, m) for d in days for m in range(5)])
    paths = []
    for exp in ('e1152', 'e1153'):
        with np.load(ROOT / exp / f'eval_{fit}_{fold}.npz') as z:
            assert digest == z['digest'].item()
            np.testing.assert_array_equal(z['day'], days)
            paths.append((z['codes'], z['signals']))
    scores = np.empty((3, 6, len(obs)))
    cached = np.zeros((2, 6), int)
    for j in range(6):
        for _ in range(12):
            obs, _ = base.advance(env, fb, 1., floor)
        scores[2, j] = obs[:, 0]
        for arm, (codes, signals) in enumerate(paths):
            neutral = (codes & ((1 << j) - 1)) == 0
            seen = neutral.any(0)
            chosen = neutral.argmax(0)
            pos = np.flatnonzero(seen)
            scores[arm, j, seen] = signals[chosen[pos], pos, j]
            missing = np.flatnonzero(~seen)
            if len(missing):
                scores[arm, j, missing] = forecast.masked.daily_score(
                    env, missing, 'persist', cal, models[arm], fb, floor)
            # 모든 중립 이력의 값과, 따로 실행한 중립 예보 두 개를 확인한다.
            q, sample = np.nonzero(neutral)
            np.testing.assert_array_equal(scores[arm, j, sample], signals[q, sample, j])
            probes = pos[[0, -1]] if len(pos) else np.array([0, len(obs)-1])
            fresh = forecast.masked.daily_score(env, probes, 'persist', cal, models[arm], fb, floor)
            np.testing.assert_allclose(scores[arm, j, probes], fresh, atol=1e-11, rtol=0.)
            cached[arm, j] = seen.sum()
    with np.load(ROOT / 'e1143' / f'fit_{fit}.npz') as z:
        assert z['digest'].item() == digest
        np.testing.assert_array_equal(z['schedules'][1 << np.arange(6)], np.eye(6))
        np.testing.assert_array_equal(z['day'][held], days)
        values = z['metrics'][:, (held[:,None]*5+np.arange(5)).ravel(), 1]
        target = values[1 << np.arange(6)]-values[0]
    assert np.isfinite(scores).all() and np.isfinite(target).all()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f'{fit}_{fold}.part.npz'
    np.savez_compressed(tmp, day=days, score=scores.reshape(3,6,27,5),
                        target=target.reshape(6,27,5), cached=cached, digest=digest)
    tmp.replace(OUT / f'{fit}_{fold}.npz')
    print(f'평가 완료 {fit} {fold}', flush=True)


if __name__ == '__main__':
    evaluate(*map(int, sys.argv[1:]))
