"""Score the oxygen ceiling against direct ammonia PI and both DO setpoints."""
import argparse
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("setpoint_report",HERE.parent/"e361/report.py")
setpoints=importlib.util.module_from_spec(spec)
spec.loader.exec_module(setpoints)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    setpoints.run(parser.parse_args().root,output=HERE,override=True)
