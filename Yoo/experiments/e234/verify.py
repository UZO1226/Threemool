"""Verify the actual encoder intervention and exact held-member dynamics."""
import sys
import joblib
import numpy as np
import torch
from representation_trial import OUT, base


def check_neutral():
    agent = base.make_agent("ppo", 8)
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    for world in ("raw", "refit"):
        _, dev, env, floor = base.world(world, exact=True)
        eps = [(day, 4) for day in dev]
        env.reset(eps)
        _, trace, actions = base.roll(agent, env, model, floor, False)
        assert not np.any(actions)
        with np.load(base.ROOT / f"e229/eval/{world}/controls.npz") as z:
            mask = z["member"] == 4
            assert list(zip(z["day"][mask], z["member"][mask])) == eps
            np.testing.assert_allclose(z["neutral"][mask], trace, rtol=0, atol=1e-8)
        print(world, "independent native neutral transitions", len(eps)*95, flush=True)


def check_encoders():
    for seed in range(8,16):
        initial = base.make_agent("frozen", seed).fixed_encoder.state_dict()
        for arm in ("full", "frozen"):
            path = OUT / arm / f"seed{seed}/last/representation.pt"
            saved = torch.load(path, weights_only=True, map_location="cpu")["fixed_encoder"]
            changed = sum(not torch.equal(initial[k], saved[k]) for k in initial)
            assert (changed > 0) == (arm == "full")
            print(seed, arm, "changed encoder tensors", changed, "of", len(initial))


if __name__ == "__main__":
    if sys.argv[1] == "neutral":
        check_neutral()
    else:
        check_encoders()
