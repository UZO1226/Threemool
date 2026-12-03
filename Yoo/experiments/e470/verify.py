"""Reintegrate the three frozen-feature policies and their probability mixtures."""
import argparse
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("period_physical_audit",HERE.parent/"e463"/"verify.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    audit.verify(p.parse_args().root,"e470_guarded_action_contrast",HERE,("interaction","random","fcsrl"))
