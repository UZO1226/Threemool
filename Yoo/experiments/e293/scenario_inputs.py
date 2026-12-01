"""Prepare historical disturbance paths using only the exposed morning observation for the target."""
import numpy as np


def opening_observation(record):
    """Read the same first sample and units as the DARROW environment's reset observation."""
    exo = record["exo"][0]
    return np.asarray([*record["state"][0], exo[0] / 1000., exo[1] / 10.,
                       exo[2], exo[3], exo[4] / 50., record["air"][0] / 9000.], dtype=np.float32)


def nearest_dates(target_day, observation, dates, historical_observations, scale):
    dates = np.asarray(dates)
    history = np.asarray(historical_observations, dtype=float)
    observation = np.asarray(observation, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if (history.shape != (len(dates), 11) or observation.shape != (11,) or scale.shape != (11,)
            or len(np.unique(dates)) != len(dates) or not np.all(np.isfinite(history))
            or not np.all(np.isfinite(observation)) or not np.all(np.isfinite(scale) & (scale > 0))):
        raise ValueError("Invalid dates, observations or sensor scales for historical neighbors")
    eligible = np.flatnonzero(dates != target_day)
    if len(eligible) < 4:
        raise ValueError("Four distinct historical days are required after excluding the target")
    dx = (history[eligible] - observation) / scale
    distance = np.einsum("ij,ij->i", dx, dx)
    order = np.lexsort((dates[eligible], distance))
    return dates[eligible[order[:4]]]


def scenario_record(observation, donor_exo, donor_fraction):
    """Build an environment input from the chosen opening and one archival disturbance path."""
    x = np.asarray(observation, dtype=float)
    exo = np.array(donor_exo, dtype=float, copy=True)
    frac = np.array(donor_fraction, dtype=float, copy=True)
    if (x.shape != (11,) or exo.shape != (96, 9) or frac.shape != (96, 5)
            or not np.isfinite(x).all() or not np.isfinite(exo).all()
            or not np.isfinite(frac).all() or (frac < 0).any()
            or not np.allclose(frac.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError("Invalid morning observation, historical influent or zone fractions")
    # BatchEnv reads these three arrays at reset only. Subsequent state and air come from its dynamics and controller.
    state = np.zeros((96, 5))
    air = np.zeros(96)
    zone = np.zeros((96, 5))
    state[0] = x[:5]
    exo[0, :5] = x[5:10] * [1000., 10., 1., 1., 50.]
    air[0] = x[10] * 9000.
    zone[0] = frac[0] * air[0]
    return dict(state=state, air=air, zone=zone, exo=exo, frac=frac)
