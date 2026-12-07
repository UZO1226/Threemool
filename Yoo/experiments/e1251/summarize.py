"""Compute the preregistered counts from saved trajectories, in physical units."""
from pathlib import Path
import argparse
import csv
import json

import numpy as np

WORLDS = ('v11', 'past148')


def trajectories(data):
    mapping = data['mapping']
    paths = data['paths'][mapping]
    ref = paths[np.arange(len(paths)), data['baseline']][:, None]
    first = paths[:, :, 0, 0].reshape(-1, 5, 5)
    saved = (ref[..., 0] - paths[..., 0]).sum(axis=2) / 4
    violations = []
    for component, threshold in [(1, 4), (2, 2)]:
        difference = ((paths[..., component] > threshold).sum(axis=2) -
                      (ref[..., component] > threshold).sum(axis=2))
        violations.append(difference * 15)
    scores = np.stack([saved, *violations], axis=-1).reshape(-1, 5, 5, 3).mean(axis=1)
    return first, scores


def rows_for_start(directory, start):
    inputs = [np.load(directory / f'{world}_{start}.npz') for world in WORLDS]
    for key in ('day', 'first', 'baseline', 'proposals', 'mapping'):
        np.testing.assert_array_equal(inputs[0][key], inputs[1][key])
    results = [trajectories(data) for data in inputs]
    first = results[0][0]
    np.testing.assert_array_equal(first, results[1][0])
    days = inputs[0]['day']
    assert len(days) == 33 and first.shape == (33, 5, 5)
    baseline = inputs[0]['baseline'].reshape(-1, 5)
    assert np.all(baseline == baseline[:, :1])
    for i, day in enumerate(days):
        reference = baseline[i, 0]
        earlier = []
        for c in range(5):
            flow = first[i, :, c]
            unique = all(np.max(abs(flow - other)) > 1e-6 for other in earlier)
            if unique:
                earlier.append(flow)
            cut = (first[i, :, reference] - flow).mean()
            row = dict(day=str(day), period='early' if i < 16 else 'late', start=start,
                       candidate=c, baseline=int(reference), representative=unique,
                       first_cut_m3h=cut, eligible=bool(unique and cut > 1e-6))
            for world, (_, scores) in zip(WORLDS, results):
                saved, nh4, do = scores[i, c]
                row.update({f'saved_{world}': saved, f'nh4_min_{world}': nh4,
                            f'do_min_{world}': do,
                            f'positive_{world}': bool(row['eligible'] and saved >= 1
                                                      and nh4 <= 0 and do <= 0)})
            yield row
    for data in inputs:
        data.close()


def summarize(rows):
    starts = {(r['day'], r['start']) for r in rows}
    days = {d for d, _ in starts}
    eligible = [r for r in rows if r['eligible']]
    positive = [{(r['day'], r['start'], r['candidate']) for r in eligible
                 if r[f'positive_{w}']} for w in WORLDS]
    joint = positive[0] & positive[1]
    union = positive[0] | positive[1]
    cut_starts = {(r['day'], r['start']) for r in eligible}
    joint_days = {d for d, _, _ in joint}
    gates = [2 * len(cut_starts) >= len(starts), 2 * len(joint_days) >= len(days),
             bool(union) and 2 * len(joint) >= len(union)]
    return dict(days=len(days), starts=len(starts), proposals=len(rows),
                unique=sum(r['representative'] for r in rows), eligible=len(eligible),
                cut_starts=len(cut_starts), joint_days=len(joint_days),
                v11=len(positive[0]), past148=len(positive[1]), both=len(joint),
                either=len(union), jaccard=len(joint)/len(union) if union else None,
                gates=gates, passed=all(gates))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    rows = [r for start in [0, 24, 48, 72] for r in rows_for_start(directory, start)]
    with (directory / 'branches.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    periods = {p: summarize([r for r in rows if r['period'] == p]) for p in ('early', 'late')}
    print(json.dumps(periods, indent=2))
