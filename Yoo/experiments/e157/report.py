"""Build paired summaries directly from completed trajectories and e155 controls."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e157.evaluate import ARMS, HERE, METRICS, MODELS, OUTPUT, ref, reference_log


def daily(path, day_ids, members):
    with np.load(path) as log:
        np.testing.assert_array_equal(log['day'], day_ids)
        np.testing.assert_array_equal(log['member'], members)
        air, nh4, do = (log[k] for k in ('air', 'v_nh4', 'v_do'))
        assert air.shape == nh4.shape == do.shape == (200, 95)
        assert np.isfinite(air).all() and np.logical_and(air >= 0, air <= ref.DE.AIR_MAX + .001).all()
        assert np.isin(nh4, [0, 1]).all() and np.isin(do, [0, 1]).all()
        totals = np.column_stack((air.sum(1) * ref.DE.STEP_H, nh4.mean(1) * 100,
                                  do.mean(1) * 100, (nh4 + do).sum(1)))
        return np.array([totals[day_ids == day].mean(0) for day in np.unique(day_ids)])


def write_csv(name, rows):
    with (HERE / name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows, paired, by_seed):
    text = ['# e157 검증 결과', '', '같은 겨울 40일과 정책 시드 5개의 평균이다. 공기량은 23.75시간당 m³, NH4와 DO는 위반 스텝의 백분율이다.', '',
            '| 모델 | 구성 | 공기량 | NH4 (%) | DO (%) | 비용 |',
            '| --- | --- | ---: | ---: | ---: | ---: |']
    for r in rows:
        text.append(f"| {r['model']} | {r['arm']} | {r['air']:,.0f} | {r['nh4']:.3f} | {r['do']:.3f} | {r['cost']:.3f} |")
    text += ['', '## 구성 요소를 바꾼 효과', '',
             '각 셀은 후보에서 기준을 뺀 날짜 짝차와 5일 블록 95% 구간이다. 위반률 차이의 단위는 %p다. 마지막 열은 시드 안에서 공기가 줄고 두 위반률이 모두 늘지 않은 시드 수다.', '',
             '| 모델 | 후보 | 기준 | 공기량 차이 | NH4 차이 | DO 차이 | 공동 통과 |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    groups = {}
    for row in paired:
        groups.setdefault((row['model'], row['arm'], row['reference']), {})[row['metric']] = row
    for (model, arm, other), metrics in groups.items():
        cells = []
        for key in ('air', 'nh4', 'do'):
            r = metrics[key]
            precision = 0 if key == 'air' else 3
            cells.append(f"{r['delta']:+,.{precision}f} [{r['lower']:+,.{precision}f}, {r['upper']:+,.{precision}f}]")
        seeds = [r for r in by_seed if (r['model'], r['arm'], r['reference']) == (model, arm, other)]
        assert len(seeds) == 5
        passed = sum(r['air'] < 0 and r['nh4'] <= 0 and r['do'] <= 0 for r in seeds)
        text.append('| ' + ' | '.join([model, arm, other, *cells, f'{passed}/5']) + ' |')
    text += ['', '95% 구간은 정책 시드와 구성원을 고정했을 때 날짜 변동을 나타낸다. 두 평가 모델은 검증 날짜를 공유한다. 구성의 뜻과 사전 기준은 [실험 설명](README.md)에 있다.', '']
    (HERE / 'results.md').write_text('\n'.join(text))


def main():
    with np.load(reference_log('v11', 0, 'shield')) as baseline:
        days, members = baseline['day'], baseline['member']
    assert len(np.unique(days)) == 40
    assert all(set(members[days == d]) == set(range(5)) for d in np.unique(days))
    rows, paired, by_seed = [], [], []
    for ev in MODELS:
        arms = {}
        for arm in ('none', 'risk', 'shield', *ARMS, 'actor_shield', 'actor_cut_only'):
            data = []
            for seed in ref.SEEDS:
                if arm in (*ARMS, 'actor_cut_only'):
                    path = OUTPUT / f'{ev}_{seed}_{arm}.npz'
                elif arm == 'actor_shield':
                    path = reference_log(ev, seed, 'shield', 'fcsrl_actor')
                else:
                    path = reference_log(ev, seed, arm)
                data.append(daily(path, days, members))
            arms[arm] = np.stack(data)
            rows.append(dict(model=ev, arm=arm, **dict(zip(METRICS, arms[arm].mean(axis=(0, 1))))))
        comparisons = [(arm, 'shield') for arm in ARMS]
        comparisons += [('actor_cut_only', other) for other in ('actor_shield', 'cut_only', 'shield')]
        for arm, other in comparisons:
            difference = arms[arm] - arms[other]
            for seed, m in zip(ref.SEEDS, difference.mean(axis=1)):
                by_seed.append(dict(model=ev, arm=arm, reference=other, seed=seed, **dict(zip(METRICS, m))))
            for key, values in zip(METRICS, difference.mean(axis=0).T):
                lo, hi = ref.block_ci(values, np.random.default_rng(0))
                paired.append(dict(model=ev, arm=arm, reference=other, metric=key, delta=values.mean(), lower=lo, upper=hi))
    write_markdown(rows, paired, by_seed)
    write_csv('means.csv', rows)
    write_csv('differences.csv', paired)
    write_csv('seeds.csv', by_seed)
    for r in rows:
        print(r['model'], r['arm'], *[round(r[k], 3) for k in METRICS])
    for r in paired:
        if r['arm'] == 'cut_only':
            print(r['model'], r['metric'], *[round(r[k], 3) for k in ('delta', 'lower', 'upper')])


if __name__ == '__main__':
    main()
