"""Independently compare all trained policies on their training dates and on the same check dates."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("expanded_cost_policy", HERE / "evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)
sys.path.insert(0, str(HERE.parent / "e421"))
import veto

# e420's independent verifier integrates the raw physical records directly.
spec = importlib.util.spec_from_file_location("replay_measure", HERE.parent / "e420" / "verify_replays.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)
NAMES = verifier.MEASURES


def score(trace, baseline, end):
    base = verifier.physical(baseline, end)
    delta = verifier.physical(trace, end) - base
    saving = -100*delta[0]/base[0]
    safe = bool((delta[1:] <= [1e-9, 1e-9, .05+1e-9]).all())
    return dict(saving_pct=saving, safe=safe, half=safe and saving >= .5, **dict(zip(NAMES, delta)))


def verify(root, seed):
    dest = root / evaluate.PROJECT / f"s{seed}"
    rules = pd.read_csv(dest / "rules.csv").set_index("cohort")
    expected = pd.read_csv(dest / "metrics.csv").set_index(["cohort", "world", "end"])
    original = root / evaluate.controller.PROJECT / f"s{seed}"
    outputs, contrasts = [], []
    for world in evaluate.prior.pi.WORLDS:
        fit = evaluate.prior.load(root, seed, "fit", world)
        broad = evaluate.load(root, seed, world)
        check = evaluate.prior.load(root, seed, "check", world)
        with np.load(root / "e325_overnight" / f"s{seed}" / "check" / world / "neutral.npz") as ref:
            for key in ("day", "member"):
                np.testing.assert_array_equal(ref[key], getattr(check, key))
            neutral = np.stack([ref[k] for k in ("air", "nh4", "max_do")], axis=-1)
            np.testing.assert_array_equal(neutral, check.neutral)
        previous = None
        for cohort in ("historical12", "frozen12", "frozen83"):
            policy = veto.decode(json.loads(rules.loc[cohort, "model"]))
            train = fit if cohort == "historical12" else broad
            keep = np.isin(train.day, fit.day) if cohort == "frozen12" else np.ones(len(train.day), bool)
            rows = np.flatnonzero(keep)
            assert len(np.unique(train.day[rows])) == rules.loc[cohort, "days"]
            masks = evaluate.contrast.route(policy, train, rows)
            training = train.paths[masks, rows]
            source = original / f"check_{world}_water_air.npz" if cohort == "historical12" else dest / f"{cohort}_{world}.npz"
            with np.load(source) as result:
                for key in ("day", "member", "code"):
                    np.testing.assert_array_equal(result[key], getattr(check, key))
                actual, selection = result["trace"], result["mask"]
            check_rows = np.arange(len(check.day))
            np.testing.assert_array_equal(selection, evaluate.contrast.route(policy, check, check_rows))
            np.testing.assert_array_equal(actual, check.paths[selection, check_rows])
            for end in (95, 120):
                trained = score(training, train.neutral[rows], end)
                confirmed = score(actual, neutral, end)
                old = expected.loc[(cohort, world, end)]
                np.testing.assert_allclose([confirmed[k] for k in ["saving_pct", *NAMES]], old[["saving_pct", *NAMES]].to_numpy(float), atol=1e-8, rtol=0)
                assert (confirmed["half"], confirmed["safe"]) == (old.half, old.safe)
                outputs.append(dict(seed=seed, cohort=cohort, world=world, end=end,
                                    dates=len(set(train.day[rows])), **trained))
                if previous is not None:
                    prev_name, prev_mask, prev_trace = previous
                    changed = selection != prev_mask
                    np.testing.assert_array_equal(changed, (actual != prev_trace).any(axis=(1, 2)))
                    delta = verifier.physical(actual, end) - verifier.physical(prev_trace, end)
                    contrasts.append(dict(seed=seed, prior=prev_name, cohort=cohort, world=world, end=end,
                                          changed_paths=int(changed.sum()), changed_days=len(set(check.day[changed])),
                                          extra_saving_pct=-100*delta[0]/verifier.physical(neutral, end)[0],
                                          **dict(zip(NAMES, delta))))
            previous = cohort, selection, actual
    for name, records in (("training_policy", outputs), ("paired_check", contrasts)):
        pd.DataFrame(records).to_csv(dest / f"{name}.csv", index=False)
    print(seed, "independently verified train and check trajectories", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    args = p.parse_args()
    if args.seed is not None:
        verify(args.root, args.seed)
    else:
        for name in ("training_policy", "paired_check"):
            pd.concat([pd.read_csv(args.root / evaluate.PROJECT / f"s{s}" / f"{name}.csv")
                       for s in range(10,15)]).to_csv(HERE / f"{name}.csv", index=False)
