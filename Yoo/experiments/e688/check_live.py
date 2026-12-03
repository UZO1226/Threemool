from argparse import ArgumentParser
from pathlib import Path

from joint_selection import HERE,MODES
from live_tables import run


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("method",choices=MODES)
    args = p.parse_args()
    run(args.root,args.method,directory=HERE)
