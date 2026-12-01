"""Reconstruct guarded actions from sklearn models, independently of fast policy."""
import numpy as np


def reconstructed_action(obs, base, models, policy, offsets):
    obs = np.asarray(obs)
    offsets = np.broadcast_to(np.asarray(offsets, dtype=float), (len(obs),))
    original = np.asarray(base.act_det(obs)).reshape(-1)
    old = np.clip(original[:, None] + [0, -.125, .125, -.25, .25], -1, 1)
    old_x = np.column_stack((np.repeat(obs, 5, axis=0), old.reshape(-1)))
    old_risk = np.clip(np.column_stack([m.predict(old_x) for m in models]), 0, 1).sum(-1).reshape(-1, 5)
    reference = np.clip(old[np.arange(len(obs)), old_risk.argmin(-1)] + policy.config['reference_fixed_offset'], -1, 1)
    candidates = np.clip(reference[:, None] + [0, -.125, .125, -.25, .25, -.375, .375, -.5, .5], -1, 1)
    x = np.column_stack((np.repeat(obs, 9, axis=0), candidates.reshape(-1)))
    components = np.clip(np.column_stack([m.predict(x) for m in models]), 0, 1).reshape(-1, 9, 2)
    risk = components.sum(-1)
    cfg = policy.config['do_shield']['upper_config']
    def upper(state, action):
        current = state[:, 2:5].max(-1)
        point = np.maximum(current + policy.original_forecast.predict(np.column_stack((state, action))), 0.)
        groups = np.digitize(current, [1., 1.5, 2.])
        return np.maximum(point + np.asarray(cfg['stratum_margins'])[groups], current + cfg['persistence_margin'])
    ref_upper = upper(obs, reference)
    allowed = np.all(components <= components[:, :1, :] + 1e-12, axis=-1)
    allowed &= upper(np.repeat(obs, 9, axis=0), candidates.reshape(-1)).reshape(-1, 9) <= np.maximum(2., ref_upper[:, None]) + 1e-12
    candidates = np.where(allowed, candidates, reference[:, None])
    risk = np.where(allowed, risk, risk[:, :1])
    low = candidates[np.arange(len(obs)), (risk + policy.config['lambda_low'] * (candidates - candidates[:, :1])).argmin(-1)]
    high = candidates[np.arange(len(obs)), (risk + policy.config['lambda_high'] * (candidates - candidates[:, :1])).argmin(-1)]
    weight = policy.config['low_policy_weight']
    choice = low if policy.config['lambda_low'] == policy.config['lambda_high'] else weight * low + (1 - weight) * high
    signal = (risk[:, 0] - risk.min(-1) > 1e-12) & (not policy.config['reference_only'])
    choice = np.where(signal, choice, reference)
    proposed = np.clip(choice + offsets, -1, 1)
    fallback = upper(obs, proposed) > np.maximum(2., ref_upper) + 1e-12
    expected = np.where(fallback, reference, proposed)
    assert np.all(upper(obs, expected) <= np.maximum(2., ref_upper) + 1e-12)
    return expected, fallback
