"""Test when pre-existing observed 45-minute proposals can supply needed alternative actions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e525"))
import enumerate_sets as locations

PROJECT = "e526_existing_early_proposals"
SOURCES = {"future_water": ("e513_two_stage_delivery", "anticipate"),
           "sensors": ("e518_paired_continuation_contrast", "sensors"),
           "future_joint": ("e520_suffix_cost_contrasts", "anticipate")}


def get_proposals(root, seed, stage, cases, plans, menus):
    choices = {}
    for source, (project, method) in SOURCES.items():
        path = root / project / f"s{seed}"
        logs = pd.read_csv(path / "decisions.csv").query("stage==@stage and method==@method")
        bits = []
        for w, world in enumerate(locations.prior.early.edit.WORLDS):
            day, member, code = cases[w][:3]
            rows = np.flatnonzero(code)
            with np.load(path / f"{stage}_{world}_{method}.npz") as f:
                np.testing.assert_array_equal(day, f["day"])
                np.testing.assert_array_equal(member, f["member"])
                picks = f["mask"]
            actual = logs.query("world==@world").set_index(["day","member"]).loc[list(zip(day[rows],member[rows]))]
            np.testing.assert_array_equal(actual.at45 % 4, picks[rows] % 4)
            np.testing.assert_array_equal(actual.parent, plans[w]["parent"][rows])
            np.testing.assert_array_equal(picks % 2, plans[w]["flex"] % 2)
            bits.append((picks >> 1) & 1)
        choices[source] = np.array(bits)
    flip = []
    for w, menu in enumerate(menus):
        base = (plans[w]["flex"] >> 1) & 1
        flip.append(np.array([1-v if np.any(((opts >> 1) & 1) != v) else v for v, opts in zip(base, menu)]))
    choices["opposite"] = np.array(flip)
    return choices


def run(root, seed):
    rows, witness = [], []
    reference = pd.read_csv(HERE.parent/"e524"/"bounds.csv").query(
        "seed==@seed and free45 and not allow_gap and objective=='flow'").set_index("stage")
    for stage in ("fit", "check"):
        cases, plans, menus, _, _ = locations.prepare(root, seed, stage)
        original = np.array([(plan["flex"] >> 1) & 1 for plan in plans])
        proposals = get_proposals(root, seed, stage, cases, plans, menus)
        for source, bits in proposals.items():
            diff = bits != original
            values = []
            for gate in ("always", "shared", "separate"):
                allowed = []
                for w, menu in enumerate(menus):
                    world = []
                    for r, opts in enumerate(menu):
                        bit = (opts >> 1) & 1
                        valid = bit == bits[w,r]
                        if gate != "always":
                            valid |= bit == original[w,r]
                        assert valid.any()
                        world.append(opts[valid])
                    allowed.append(world)
                common = np.flatnonzero(diff.all(0)) if gate == "shared" else []
                value, selected = locations.prior.early.solve(cases, plans, allowed, "flex", False, True,
                                                             shared_revision=common)
                values.append(np.inf if value is None else value)
                key = dict(seed=seed, stage=stage, source=source, gate=gate)
                rows.append(dict(**key, feasible=value is not None, minimum=value,
                                 disagreements=int(diff.any(0).sum()), both=int(diff.all(0).sum())))
                if value is not None:
                    opts = np.array([v["mask"] for v in selected]).reshape(original.shape)
                    picked = ((opts >> 1) & 1) != original
                    assert (~picked | diff).all()
                    if gate == "always":
                        np.testing.assert_array_equal(picked, diff)
                    if gate == "shared":
                        np.testing.assert_array_equal(picked[0,common], picked[1,common])
                    witness.extend(dict(**key, **v) for v in selected)
            assert values[0] >= values[1] >= values[2]
            if source == "opposite":
                ref = reference.loc[stage]
                assert ref.feasible == np.isfinite(values[2])
                if ref.feasible:
                    assert values[2] == ref.minimum
    dest = root / PROJECT / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "bounds.csv", index=False)
    pd.DataFrame(witness).to_csv(dest / "witness.csv", index=False)
    print(seed, "proposal timing, shared gates and suffix outcomes verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    a = p.parse_args()
    if a.seed is None:
        for name in ("bounds", "witness"):
            df = pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
            df.to_csv(HERE/f"{name}.csv", index=False)
            if name == "bounds":
                df.pivot(index=["seed","source","gate"],columns="stage",values="feasible").to_csv(HERE/"by_seed.csv")
    else:
        run(a.root, a.seed)
