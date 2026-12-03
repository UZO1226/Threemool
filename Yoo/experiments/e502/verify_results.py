"""Reintegrate raw operating traces and compare the planned controls."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e500"))
from verify import verify

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root, HERE, "e502_balanced_response_costs",
           ('equal', 'pre_balance', 'response_balance', 'full_balance'),
           (('equal', 'pre_balance'), ('equal', 'response_balance'), ('equal', 'full_balance')))
