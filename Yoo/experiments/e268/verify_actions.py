"""Verify that the two standardized update directions change the original actors as specified."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from water_head import ActionHead, WaterHead
from head import LIMIT, ROOT, measured_inputs, park, save_complete


@torch.no_grad()
def verify(pca, out):
    c = park.choices
    c.base.DeviceConfig().select_device(-1)
    torch.set_num_threads(1)
    prefix = ROOT / "e139/main/prefix108"
    prep = prefix / "prepared"
    split, days = c.folds.load_days(prep / "data.pkl")
    obs = measured_inputs(days, split["train"][:84])
    assert len(obs) == 84 * 95
    rows = []
    for seed in range(10, 15):
        agent = c.trial.factory("fcsrl", seed, prep, c.base.common.config(66))
        agent.load(prefix / f"fcsrl/seed_{seed}/model_final")
        old, new = ActionHead(agent, obs), WaterHead(agent, obs)
        with np.load(pca / f"s{seed}/fit.npz") as recorded:
            np.testing.assert_allclose(old.basis, recorded["basis"], atol=2e-7, rtol=2e-7)
            np.testing.assert_allclose(old.center, recorded["center"], atol=2e-7, rtol=2e-7)
            old.basis, old.center = recorded["basis"], recorded["center"]
        hidden = old.hidden(obs)
        original = agent.act_det(obs).ravel()
        normalized_obs = agent._t(agent.obs_normalizer(obs))
        original_mean = agent.dist(normalized_obs).mean.numpy().ravel().copy()
        old_scores = (hidden - old.center) @ old.basis.T
        for j, axis in enumerate(np.eye(3)[1:]):
            new.set(axis)
            new_proposed = agent.act_det(obs).ravel()
            observed_shift = agent.dist(normalized_obs).mean.numpy().ravel() - original_mean
            expected_shift = LIMIT * ((hidden - new.center) @ new.basis[j])
            np.testing.assert_allclose(observed_shift, expected_shift, atol=1.5e-6, rtol=1e-5)
            np.testing.assert_allclose(expected_shift.std(ddof=1), LIMIT, atol=1e-12)
            old.set(axis)
            old_proposed = agent.act_det(obs).ravel()
            projection = old_scores @ np.linalg.lstsq(old_scores, expected_shift, rcond=None)[0]
            residual = expected_shift - projection
            rows.append(dict(seed=seed, axis=j+1, observations=len(obs),
                             outside_pca_pct=100 * np.dot(residual, residual) / np.dot(expected_shift, expected_shift),
                             mean_abs_proposal_change=4500*np.abs(new_proposed-original).astype(float).mean(),
                             mean_abs_pls_pca_difference=4500*np.abs(new_proposed-old_proposed).astype(float).mean()))
        for theta in (np.array([.5, 0., 0.]), np.array([-1., 0., 0.]), np.zeros(3)):
            old.set(theta)
            a = agent.act_det(obs)
            new.set(theta)
            np.testing.assert_array_equal(a, agent.act_det(obs))
        np.testing.assert_array_equal(agent.act_det(obs).ravel(), original)
    save_complete(pd.DataFrame(rows), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pca", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    verify(args.pca, args.out)
