"""Verify trigger identity, cancellation and commitment bounds of every operated policy."""
import numpy as np
from trigger_response import METHODS, TriggerResponse, encode, fit, replay
from run_load import main, verify_stream
from load_rule import Rule

PROJECT = "e306_trigger_response"


def validate(root, stage, seed):
    cell = root / PROJECT / f"s{seed}"
    with np.load(cell/f"rules_{stage}.npz") as locked:
        base = locked[METHODS[0]][:,:11]
        for method in METHODS:
            np.testing.assert_array_equal(locked[method][:,:11],base)
    anchors = [Rule(int(r[0]),int(r[1]),bool(r[2]),int(r[3]),tuple(r[4:])) for r in base]
    for world in ("raw","refit"):
        for method in METHODS:
            with np.load(cell/stage/world/(method+".npz")) as trace:
                codes = trace["code"]
                original = verify_stream(anchors,"load",trace["readings"])
                mask = (original>=4) & (original<=18)
                slot = (original-1)//3
                used = (codes-1)//3
                assert ((codes==0) | ((original>0) & ((slot==used) | (mask & (used==slot+1))))).all()
                if method == "cancel_only":
                    assert ((codes==0)|(codes==original)).all()
                if method == "mandatory":
                    np.testing.assert_array_equal(codes>0,original>0)
                if stage in ("fit","check"):
                    with np.load(root/"e302_load_crossing"/f"s{seed}"/stage/world/"load.npz") as parent:
                        np.testing.assert_array_equal(original,parent["code"])
                        np.testing.assert_array_equal(trace["readings"],parent["readings"])


if __name__=="__main__":
    main(project=PROJECT, signals={m:m for m in METHODS}, planner=fit, validate=validate,
         controller=TriggerResponse, encode=encode, replay=replay)
