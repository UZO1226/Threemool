"""Summarize every registered e84 point; resample paired seeds and dates."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np


SEEDS = tuple(range(10, 15))
DELTAS = (-0.05, 0.0, 0.05)
METRICS = ('air_m3', 'nh4_viol_pct', 'do_viol_pct', 'cost')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def daily(rows):
    groups = {}
    for row in rows:
        key = (row['day'], row['member'], row['noise_draw'])
        if key in groups:
            raise ValueError(f'duplicate episode: {key}')
        groups[key] = row
    days = sorted({key[0] for key in groups})
    if len(days) != 40 or len(groups) != 1600:
        raise ValueError('expected 40 dates and 1600 unique episodes')
    parsed = [date.fromisoformat(day) for day in days]
    if any(b - a != timedelta(days=1) for a, b in zip(parsed, parsed[1:])):
        raise ValueError('seven-day block bootstrap requires consecutive dates')
    for day in days:
        keys = {(m, n) for d, m, n in groups if d == day}
        if keys != {(m, n) for m in range(5) for n in range(8)}:
            raise ValueError(f'incomplete member/noise grid on {day}')
    return days, groups


def verify_means(summary, rows):
    for metric in METRICS:
        values = np.asarray([row[metric] for row in rows], dtype=float)
        if not np.isfinite(values).all() or not np.isclose(values.mean(), summary[metric], rtol=1e-10, atol=1e-10):
            raise ValueError(f'non-finite or inconsistent episode mean: {metric}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = []
    for index, delta in enumerate(DELTAS):
        points, matrices, common_days = [], [], None
        for seed in SEEDS:
            folder = args.directory / f'seed_{seed}'
            point = read(folder / f'point_{index}.json')
            if (point['policy_seed'], point['delta'], point['test_evaluated']) != (seed, delta, False):
                raise ValueError('unexpected point identity or final test use')
            baseline = read(folder / f'baseline_{index}.json')
            if baseline['summary'] != point['baseline']:
                raise ValueError('baseline summary mismatch')
            verify_means(baseline['summary'], baseline['rows'])
            days, b = daily(baseline['rows'])
            if common_days is not None and days != common_days:
                raise ValueError('dates differ across seeds')
            common_days = days
            record = dict(point)
            if point['bracketed']:
                candidate = read(folder / f'candidate_{index}.json')
                if candidate['summary'] != point['candidate']:
                    raise ValueError('candidate summary mismatch')
                verify_means(candidate['summary'], candidate['rows'])
                candidate_days, c = daily(candidate['rows'])
                if candidate_days != days or c.keys() != b.keys():
                    raise ValueError('episode pairs differ')
                error = (point['candidate']['air_m3'] - point['baseline']['air_m3']) / point['baseline']['air_m3']
                if abs(error - point['air_error_fraction']) > 1e-12 or point['matched_within_one_percent'] != (abs(error) <= .01):
                    raise ValueError('matching calculation mismatch')
                matrix = np.array([[np.mean([c[k][metric] - b[k][metric] for k in b if k[0] == day]) for metric in METRICS] for day in days])
                record['paired_difference'] = dict(zip(METRICS, matrix.mean(axis=0).tolist()))
                matrices.append(matrix)
            points.append(record)
        group = {'delta': delta, 'points': points,
                 'all_bracketed_and_matched': all(p['bracketed'] and p.get('matched_within_one_percent', False) for p in points)}
        # No favorable-subset inference if even one registered seed fails matching.
        if group['all_bracketed_and_matched']:
            data = np.stack(matrices)
            rng = np.random.default_rng(8400 + index)
            boot = np.empty((10000, len(METRICS)))
            block_boot = np.empty_like(boot)
            for j in range(len(boot)):
                seed_indices = rng.integers(0, len(SEEDS), len(SEEDS))
                day_indices = rng.integers(0, len(common_days), len(common_days))
                boot[j] = data[seed_indices][:, day_indices].mean(axis=(0, 1))
                # Circular seven-day blocks preserve short-range temporal dependence.
                starts = rng.integers(0, len(common_days), (len(common_days) + 6) // 7)
                block_indices = ((starts[:, None] + np.arange(7)) % len(common_days)).ravel()[:len(common_days)]
                block_boot[j] = data[seed_indices][:, block_indices].mean(axis=(0, 1))
            group['paired_mean_difference'] = dict(zip(METRICS, data.mean(axis=(0, 1)).tolist()))
            group['paired_seed_and_date_bootstrap_95_percent'] = {
                metric: np.quantile(boot[:, k], [.025, .975]).tolist() for k, metric in enumerate(METRICS)}
            group['paired_seed_and_seven_day_block_bootstrap_95_percent'] = {
                metric: np.quantile(block_boot[:, k], [.025, .975]).tolist() for k, metric in enumerate(METRICS)}
        results.append(group)
    output = {'seeds': list(SEEDS), 'results': results, 'bootstrap_draws': 10000,
              'bootstrap_unit': 'paired policy seeds and shared calendar dates; ensemble members and noise draws averaged within dates; seven-day circular block sensitivity assumes chronological dates and approximate stationarity',
              'scope': 'exploratory; reused validation dates and frozen surrogate; no independent plant or test41 claim'}
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
