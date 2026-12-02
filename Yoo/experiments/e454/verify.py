"""Reintegrate dated flow and water series from the two new controls."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e449"))
from verify import check


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    check(p.parse_args().root,HERE,"e454_historical_flow_recourse",("estimated_single","estimated_fixed","estimated_recourse","oracle_single","oracle_fixed","oracle_recourse"))
