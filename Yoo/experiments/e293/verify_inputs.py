"""Check the input contract against the real reset interface without evaluating control performance."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e30"))
from darrow_env import BatchEnv, load_days
from scenario_inputs import nearest_dates, opening_observation, scenario_record


def verify(data_path):
    splits, records = load_days(data_path)
    dates = np.asarray(splits["train"][:84])
    env = BatchEnv(records, None)
    originals = env.reset([(d, 0) for d in dates])
    np.testing.assert_array_equal(originals, [opening_observation(records[d]) for d in dates])
    sd = originals[::7].astype(float).std(axis=0)
    sd[np.ptp(originals[::7], axis=0) == 0] = 1.
    inputs = {}
    for i, day in enumerate(dates):
        x = originals[i]
        # Erase all future target readings and the unavailable components of its opening sample.
        altered = {k: v.copy() for k,v in records[day].items()}
        for values in altered.values():
            values[1:] = np.nan
        altered["exo"][0,5:] = np.nan
        altered["frac"][0] = np.nan
        altered["zone"][0] = np.nan
        np.testing.assert_array_equal(opening_observation(altered), x)
        neighbors = nearest_dates(day, x, dates, originals, sd)
        other = [j for j,d in enumerate(dates) if d != day]
        manual = sorted(other, key=lambda j: (sum(((float(a)-float(b))/s)**2
                                                  for a,b,s in zip(originals[j],x,sd)), dates[j]))
        np.testing.assert_array_equal(neighbors, dates[manual[:4]])
        donor = records[neighbors[0]]
        unchanged = {k: donor[k].copy() for k in ("exo", "frac")}
        scenario = scenario_record(x, donor["exo"], donor["frac"])
        np.testing.assert_array_equal(scenario["exo"][1:], unchanged["exo"][1:])
        np.testing.assert_array_equal(scenario["exo"][0,5:], unchanged["exo"][0,5:])
        np.testing.assert_array_equal(scenario["frac"], unchanged["frac"])
        for k in ("exo", "frac"):
            np.testing.assert_array_equal(donor[k], unchanged[k])
            assert not np.shares_memory(scenario[k], donor[k])
        np.testing.assert_allclose(scenario["zone"][0].sum(), scenario["air"][0], rtol=0., atol=1e-9)
        for k in ("state", "air", "zone"):
            assert not scenario[k][1:].any()
        inputs[day] = scenario
    realized = BatchEnv(inputs, None).reset([(d, 0) for d in dates])
    np.testing.assert_array_equal(realized, originals)
    # Observation ties resolve chronologically even if the input library is reversed.
    tied = nearest_dates(dates[0], originals[0], dates[::-1], np.tile(originals[0], (len(dates),1)), sd)
    np.testing.assert_array_equal(tied, dates[1:5])
    print(f"{len(dates)} real morning resets, self-excluding neighbor lists and historical disturbance paths verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared_data", type=Path)
    verify(p.parse_args().prepared_data)
