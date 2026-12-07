"""Paired effects of target assignment under each post-decision brake setting."""
import csv
import numpy as np

from branches import experiment, out, worlds


root = experiment.root
keys = ('air_m3', 'nh4_minutes', 'do_minutes')


def metrics(trace):
    air = trace[:, :, 0].sum(1) * 0.25
    nh4 = (trace[:, :, 1] > 4).sum(1) * 15
    do = (trace[:, :, 2] > 2).sum(1) * 15
    return np.column_stack((air, nh4, do)).reshape(-1, 5, 3)


def write(name, rows):
    with (out / name).open('x') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def comparison(world, mode, method, reference, daily, base):
    change = (daily - base).mean(0)
    saving = -100 * change[0] / base[:, 0].mean()
    return dict(world=world, brake=mode, method=method, reference=reference, saving_pct=saving,
                delta_air_m3=change[0], delta_nh4_minutes=change[1], delta_do_minutes=change[2],
                passed=bool(saving >= 1 and np.all(change[1:] <= 0)))


def main():
    comparisons, effects, dates_out = [], [], []
    with np.load(root / 'e1260/locked.npz') as lock:
        blocks = lock['blocks']
        ev = blocks > 0
        days = lock['days'][ev]
        rng = np.random.default_rng(0)
        samples = np.concatenate([rng.choice(np.flatnonzero(blocks[ev] == k), size=(3000, (blocks == k).sum()))
                                  for k in range(1, 5)], axis=1)
        for world in worlds:
            with np.load(root/'e1258'/f'{world}_A.npz') as orig, np.load(root/'e1260'/f'{world}.npz') as switch, np.load(out/f'{world}.npz') as off:
                for archive in (orig, switch, off):
                    np.testing.assert_array_equal(archive['day'], lock['days'])
                pairs = {'on': (metrics(orig['trace'])[ev], metrics(switch['trace'])[ev]),
                         'off': (metrics(off['A'])[ev], metrics(off['H'])[ev])}
            flags = {name: lock[f'{world}_{name}'][ev] >= .5 for name in ('now_learned', 'now_raw')}
            flags['always_H'] = np.ones((len(days), 5), dtype=bool)
            for name, use in flags.items():
                delta = {}
                for mode, (a, h) in pairs.items():
                    chosen = np.where(use[:, :, None], h, a).mean(1)
                    base = a.mean(1)
                    delta[mode] = chosen - base
                    comparisons.append(comparison(world, mode, name, mode+'_A', chosen, base))
                    if mode == 'off':
                        comparisons.append(comparison(world, mode, name, 'on_A', chosen, pairs['on'][0].mean(1)))
                interaction = delta['on'] - delta['off']
                for i, day in enumerate(days):
                    row = dict(world=world, method=name, day=day, selected=int(use[i].sum()))
                    for col, values in [('on', delta['on']), ('off', delta['off']), ('interaction', interaction)]:
                        row.update({f'{col}_{key}': x for key, x in zip(keys, values[i])})
                    dates_out.append(row)
                ci = np.quantile(interaction[samples].mean(1), [.025, .975], axis=0)
                for k, key in enumerate(keys):
                    effects.append(dict(world=world, method=name, metric=key, effect_on=delta['on'][:,k].mean(),
                                        effect_off=delta['off'][:,k].mean(), interaction=interaction[:,k].mean(),
                                        lower=ci[0,k], upper=ci[1,k]))
    write('operations.csv', comparisons)
    write('interaction.csv', effects)
    write('daily.csv', dates_out)


if __name__ == '__main__':
    main()
