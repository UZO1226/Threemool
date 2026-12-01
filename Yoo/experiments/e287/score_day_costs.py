"""Apply the registered profile metrics to the four heads and their frozen parent."""
import argparse
from pathlib import Path

from day_costs import HORIZONS, PREFIXES, PROJECT, STAGES, WORLDS
from profile_results import PROFILE_PROJECT, report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--world", choices=WORLDS)
    a = p.parse_args()
    sources = {f"{prefix}_{horizon}": PROJECT for prefix in PREFIXES for horizon in HORIZONS}
    sources["soft_actor"] = PROFILE_PROJECT
    report(a.root,[a.seed] if a.seed is not None else range(10,15),
           [a.stage] if a.stage else STAGES, [a.world] if a.world else WORLDS, PROJECT, sources)
