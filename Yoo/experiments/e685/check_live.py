"""Compare the two fitted controllers on live measurements in the original evaluations."""
from argparse import ArgumentParser
from pathlib import Path

from observed_response_policy import HERE,ResponseController
from e683.live import run


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("response","early"))
    a = p.parse_args()
    path = a.root/"e685_observed_supply_response"/f"{a.mode}.npz"
    run(a.root,range(10,15),("fit","check"),a.mode,directory=HERE,checkpoint=path,
        model_type=ResponseController,context_mode="requested")
