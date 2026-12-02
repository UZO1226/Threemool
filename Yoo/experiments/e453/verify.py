"""Verify selected paths, including the two full-information diagnostics."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e450"))
from verify import verify


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root,HERE,"e453_anchor_contrast_information",
           {"cold_change":("both","full"),"model_change":("own","full"),"effect_change":("contrast","estimated")})
