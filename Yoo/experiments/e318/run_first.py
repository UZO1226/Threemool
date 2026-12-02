"""Audit the actual binding slot and chosen candidate even if several schedules are identical."""
import numpy as np
from first_proposal import METHODS, Portfolio, encode, fit, inputs, offline, replay
from router import Gate
from trigger_response import Response, Rule
from run_load import main

PROJECT = "e318_first_proposal"


def decode(row):
    policies = []
    for r in row[:60].reshape(4,15):
        a = Rule(int(r[0]),int(r[1]),bool(r[2]),int(r[3]),tuple(r[4:11]))
        policies.append(Response(a,int(r[11]),r[12],int(r[13]),int(r[14])))
    return Gate(tuple(policies),int(row[60]),row[61],int(row[62]),int(row[63]))


def validate(root, stage, seed):
    cell = root/PROJECT/f"s{seed}"
    parent = root/"e317_portfolio"/f"s{seed}"
    historical = stage in ("fit","check")
    with np.load(cell/f"rules_{stage}.npz") as locked:
        for m in METHODS:
            np.testing.assert_array_equal(locked[m][:,:60],locked["opening"][:,:60])
            rr = [decode(r) for r in locked[m]]
            for world in ("raw","refit"):
                with np.load(cell/stage/world/(m+".npz")) as trace:
                    when, selected, ids = offline(rr,m,trace["readings"])
                    for key, expected in (("when",when),("selected",selected),("code",np.repeat(ids,5))):
                        np.testing.assert_array_equal(trace[key],expected)
                    if m=="opening" and historical:
                        with np.load(parent/stage/world/"held_week.npz") as ref:
                            for key in ref.files:
                                np.testing.assert_array_equal(trace[key],ref[key])
        if historical:
            with np.load(parent/f"rules_{stage}.npz") as ref:
                np.testing.assert_array_equal(locked["opening"],ref["held_week"])


def records(controller):
    return dict(when=controller.when, selected=controller.selected)


if __name__=="__main__":
    main(project=PROJECT, signals={m:m for m in METHODS},planner=fit,validate=validate,controller=Portfolio,
         encode=encode,replay=replay,read_inputs=inputs,controller_records=records)
