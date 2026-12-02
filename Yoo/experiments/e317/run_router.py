"""Operate the opening gate and verify common base policies against independent stored runs."""
import numpy as np
from router import Controller, METHODS, encode, fit, inputs, replay
from run_load import main

PROJECT = "e317_portfolio"


def validate(root, stage, seed):
    cell = root/PROJECT/f"s{seed}"
    parent = root/"e315_opening_quality"/f"s{seed}"
    historical = stage in ("fit","check")
    with np.load(cell/f"rules_{stage}.npz") as locked:
        base = locked["held_week"][:,:60]
        for m in METHODS:
            np.testing.assert_array_equal(locked[m][:,:60], base)
        if historical:
            with np.load(parent/f"rules_{stage}.npz") as old:
                np.testing.assert_array_equal(base[:,15:30], old["pooled"][:,1:16])
                np.testing.assert_array_equal(base[:,30:60], old["quality"][:,1:])
    if historical:
        for world in ("raw","refit"):
            folder = cell/stage/world
            for new, source in (("ratio","quality"), ("pooled","pooled")):
                with np.load(folder/(new+".npz")) as a, np.load(parent/stage/world/(source+".npz")) as b:
                    for k in b.files:
                        np.testing.assert_array_equal(a[k], b[k])
            with np.load(folder/"ratio.npz") as ref, np.load(folder/"pooled.npz") as pooled, np.load(parent/stage/world/"swapped.npz") as other:
                for m in METHODS[:3]:
                    with np.load(folder/(m+".npz")) as trace:
                        ids = trace["code"]
                        assert ((ids==0)|(ids==ref["code"])|(ids==other["code"])|(ids==pooled["code"])).all()


if __name__ == "__main__":
    main(project=PROJECT, signals={m:m for m in METHODS}, planner=fit, validate=validate,
         controller=Controller, encode=encode, replay=replay, read_inputs=inputs)
