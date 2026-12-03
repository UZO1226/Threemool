"""Test action-dependent feasibility at the reached 45-minute decision."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e641 import midpoint
from e633.verify import load_agent
from e413 import feedback_gate
from e661 import sensor_tree

# e661's verifier imports its policy module by the local script name.
sys.path.insert(0, str(HERE.parent / "e661"))
from e661 import audit

INDEX = midpoint.first.KEY + midpoint.first.ID
FAMILIES = {"flow": ["low_mid_flow", "mid_high_flow"],
            "risk": ["low_mid_risk", "mid_high_risk"]}


@torch.no_grad()
def measured(root, key, agent, calendar):
    seed, stage, world = key
    day, member, code, bits, ends, _, _ = midpoint.source(root, *key, calendar)
    suffix = Path(f"s{seed}") / f"{stage}_{world}.npz"
    rr = np.flatnonzero(code)
    with np.load(root / "e416_four_flow_choices" / suffix) as archive:
        nodes = 1 + bits[rr] % 2
        first = archive["sensors"][nodes[:, 0], rr]
        second = archive["sensors"][nodes[:, 1], rr]
        np.testing.assert_array_equal(first, second)
        branches = archive["actions"][nodes[:, 0], rr]
        np.testing.assert_array_equal(branches, archive["actions"][nodes[:, 1], rr])
    with np.load(root / midpoint.PROJECT / suffix) as archive:
        for field, expected in (("code", code), ("member", member), ("day", day)):
            np.testing.assert_array_equal(archive[field], expected)
        signal = archive["signals"][rr]
        low, high = ends[rr].T
        middle = signal[:, -1]
        np.testing.assert_array_equal(signal[:, 4:6], ends[rr])
        np.testing.assert_array_equal(middle, archive["trace"][rr, 15+6*((code[rr]-1)//3), 0])
        assert ((low <= middle) & (middle <= high)).all()
    state = agent.encoder.zs(agent._t(agent.obs_normalizer(first.astype(np.float32))))
    offers = (low, middle, high)
    scores = [feedback_gate.risk(agent, state, flow, True) for flow in offers]
    for flow, value in zip(offers, scores):
        for side in (0, 1):
            same = flow == branches[:, side]
            np.testing.assert_allclose(value[same], branches[same, side+2], atol=2e-6, rtol=3e-5)
    for j in (0, 1):
        equal = offers[j] == offers[j+1]
        np.testing.assert_array_equal(scores[j][equal], scores[j+1][equal])
    decoded = np.zeros((len(day), 4))
    decoded[rr] = np.stack((np.round(middle-low), np.round(high-middle),
                            (scores[0]-scores[1]).round(6), (scores[1]-scores[2]).round(6)), axis=1)
    record = pd.DataFrame(decoded, columns=FAMILIES["flow"]+FAMILIES["risk"])
    record = record.assign(seed=seed, stage=stage, world=world, day=day, member=member, active=code>0)
    return record


def run(root, pilot):
    torch.set_num_threads(1)
    calendar = pd.read_csv(HERE.parent / "e638/decisions.csv").groupby(midpoint.first.KEY)
    frames = []
    for seed in range(10, 15):
        agent = load_agent(root, seed)
        for stage in ("fit", "check"):
            for world in ("raw", "refit"):
                frames.append(measured(root, (seed, stage, world), agent, calendar))
    features = pd.concat(frames, ignore_index=True).set_index(INDEX).sort_index()
    assert features.index.is_unique and len(features) == 1200
    if not pilot:
        features.to_csv(HERE / "signals.csv")
    for family, cols in FAMILIES.items():
        folder = HERE / family
        if not pilot:
            folder.mkdir(exist_ok=True)
        sensor_tree.run(root, pilot, additional=features[cols], output=folder)
        if not pilot:
            audit.run(root, additional=features[cols], output=folder)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
