"""Test the conditional action encoder on the actual two shielded flow options."""
import argparse
import copy
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e468"))
import encode

base = encode.base
PROJECT = "e470_guarded_action_contrast"
METHODS = ("interaction", "random", "fcsrl")


class Contrasts(encode.Representations):
    def __init__(self, study, smoke):
        base.Policy.__init__(self, smoke)
        self.agent = study.agent
        self.normalization = self.agent.obs_normalizer.state()
        self.bases = {}
        self.random = copy.deepcopy(self.agent.encoder)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(470000 + study.seed)
            for layer in self.random.zsa_net.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.reset_parameters()
        self.random.eval()

    @torch.no_grad()
    def contrast(self, obs, flows, method):
        values = []
        for start in range(0, len(obs), 64):
            n = min(64, len(obs) - start)
            idx = start + np.minimum(np.arange(64), n - 1)
            normal = self.agent._t(self.agent.obs_normalizer(obs[idx]))
            action = self.agent._t(base.planner.prior.pi.old.air_to_action(flows[idx]))
            if method == "interaction":
                features = torch.cat((torch.ones_like(action[:, :1]), normal), dim=1)
                diff = features * (action[:, 1:] - action[:, :1])
            else:
                state = self.agent.encoder.zs(normal)
                network = self.agent.encoder if method == "fcsrl" else self.random
                diff = network.zsa(state, action[:, 1:]) - network.zsa(state, action[:, :1])
            values.append(diff[:n].cpu().numpy().astype(float))
        result = np.concatenate(values)
        assert np.isfinite(result).all() and self.agent.obs_normalizer.state() == self.normalization
        assert (result[flows[:, 0] == flows[:, 1]] == 0).all()
        return result

    def build(self, case):
        bank = base.build(case)
        active = bank.history.active
        obs = case.sensors[0, active].astype(np.float32)
        flow = case.actions[0, active, :2]
        bank.extra = {}
        for method in METHODS:
            value = self.contrast(obs, flow, method)
            full = np.zeros((len(active), value.shape[1]))
            full[active] = value
            bank.extra[method] = full
            np.testing.assert_allclose(self.contrast(obs[:2], flow[:2, ::-1].copy(), method),
                                       -value[:2], rtol=1e-6, atol=1e-6)
        return bank

    def projection(self, method):
        def from_observation(study, dyn, obs, exo, frac, prev_zone, flow, water):
            return self.contrast(obs, flow, method)
        return from_observation


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.seed is None:
        base.report(args.root, PROJECT, HERE, METHODS)
    else:
        study = base.planner.prior.pi.HistoricalStudy(args.seed, args.root / PROJECT)
        actor = Contrasts(study, args.smoke)
        base.shrink.run(args.root, args.seed, args.smoke, build=actor.build,
                        project_name=PROJECT, methods=METHODS, audit_baseline=True, live=actor.live, study=study)
