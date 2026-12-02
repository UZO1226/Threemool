"""Pair the two equal-budget updates on identical trajectories and audit training-only selection."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("physical_feedback", HERE / "feedback.py")
feedback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feedback)


def verify(root, seeds):
    comparisons, selected, hashes = [], [], []
    for seed in seeds:
        dest = root / feedback.PROJECT / f"s{seed}"
        history = pd.read_csv(dest / "iterations.csv")
        metrics = pd.read_csv(dest / "metrics.csv").set_index(["stage", "world", "method", "end"])
        for (stage, fold), block in history.groupby(["stage", "fold"]):
            arms = {}
            for name in ("closed_loop", "initial_feedback"):
                arm = block[block.method == name].sort_values("step")
                assert arm.step.tolist() == list(range(12))
                assert arm.chosen.sum() == 1
                winner = arm.sort_values(["max_gap", "worst_saving", "step"], ascending=[True,False,True]).iloc[0]
                assert winner.chosen
                arms[name] = arm
                selected.append(dict(seed=seed, stage=stage, fold=fold, method=name, step=winner.step,
                                     before_gap=arm.iloc[0].max_gap, after_gap=winner.max_gap,
                                     before_saving=arm.iloc[0].worst_saving, after_saving=winner.worst_saving))
            for key in ("weights", "gap"):
                # The two update schemes first differ after their second training rollout.
                assert arms["closed_loop"][key].iloc[:2].tolist() == arms["initial_feedback"][key].iloc[:2].tolist()
        for stage in ("fit", "check"):
            for world in ("raw", "refit"):
                with np.load(root / "e325_overnight" / f"s{seed}" / stage / world / "neutral.npz") as ref:
                    neutral = np.stack([ref[k] for k in ("air", "nh4", "max_do")], axis=-1)
                    days, members = ref["day"], ref["member"]
                traces, masks = {}, {}
                for name in feedback.METHODS:
                    path = dest / f"{stage}_{world}_{name}.npz"
                    hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  s{seed}/{path.name}")
                    with np.load(path) as f:
                        np.testing.assert_array_equal(f["day"], days)
                        np.testing.assert_array_equal(f["member"], members)
                        traces[name], masks[name] = f["trace"], f["mask"]
                    for end in (95,120):
                        difference = feedback.verify_replays.physical(traces[name], end) - feedback.verify_replays.physical(neutral, end)
                        np.testing.assert_allclose(difference, metrics.loc[(stage,world,name,end),feedback.verify_replays.MEASURES].to_numpy(float),
                                                   atol=1e-8, rtol=0)
                other = "initial_feedback"
                changed = masks["closed_loop"] != masks[other]
                np.testing.assert_array_equal(changed, (traces["closed_loop"] != traces[other]).any(axis=(1,2)))
                for end in (95,120):
                    base = feedback.verify_replays.physical(neutral, end)
                    delta = feedback.verify_replays.physical(traces["closed_loop"], end) - feedback.verify_replays.physical(traces[other], end)
                    comparisons.append(dict(seed=seed, stage=stage, world=world, end=end, changed=int(changed.sum()),
                                            changed_days=len(set(days[changed])), extra_saving_pct=-100*delta[0]/base[0],
                                            **dict(zip(feedback.verify_replays.MEASURES, delta))))
    return pd.DataFrame(comparisons), pd.DataFrame(selected), hashes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    args = p.parse_args()
    paired, selection, hashes = verify(args.root, [args.seed] if args.seed is not None else range(10,15))
    if args.seed is None:
        paired.to_csv(HERE / "paired_updates.csv", index=False)
        selection.to_csv(HERE / "training_selection.csv", index=False)
        (HERE / "trajectories.sha256").write_text("\n".join(hashes)+"\n")
    print("verified", len(hashes), "paired physical archives", flush=True)
