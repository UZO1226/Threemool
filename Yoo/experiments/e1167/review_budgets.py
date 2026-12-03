"""Review sensitivity using the fixed first crossing and paired calendar draws."""
from pathlib import Path

import numpy as np
from report_cal import ROOT, stats


def calendar_weights(days, seed):
    offsets = (days.astype("datetime64[D]") - np.datetime64(days[0])).astype(int)
    length = offsets[-1] + 1
    starts = np.random.default_rng(seed).integers(length, size=(399, (length+3)//4, 1))
    blocks = ((starts + np.arange(4)) % length).reshape(399,-1)[:,:length]
    counts = np.stack([np.bincount(row, minlength=length)[offsets] for row in blocks])
    return np.vstack([np.ones(len(days))/len(days), counts/counts.sum(1, keepdims=True)])


def main():
    metrics, base, codes = [], [], []
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1166/fit_{fit}.npz") as old, np.load(ROOT/f"e1167/fit_{fit}.npz") as new:
            days = new["day"]
            metrics.append(np.stack([old["metrics"][1],new["metrics"]]).reshape(2,3,9,27,5,4).mean(4))
            base.append(new["neutral"].reshape(27,5,4).mean(1))
            codes.append(np.stack([old["code"][1],new["code"]]))
    for mode in ("recorded","clock"):
        with np.load(ROOT/f"e1167/cal_{mode}.npz") as cal:
            print(mode, "NH4 floor", (cal["state"][:,:,0]==0).mean(0))
            print("N thresholds", cal["threshold"][:7,2,2:4].T)
    flags = (np.stack(codes)[...,None] & (1 << np.arange(6))) != 0
    rates = flags.mean((0,4))
    print("3rd at q2.5 old/new F,N",rates[:,[0,2],0,2], "4th q20 F",rates[:,0,6,3])
    for seed in (1121,1,2,3,4,5):
        w = calendar_weights(days,seed)
        if seed==1121: np.testing.assert_array_equal(w,stats.weights(days))
        zero = w @ np.mean(base,0)
        v = np.einsum("bd,taqdm->btaqm",w,np.mean(metrics,0)) - zero[:,None,None,None,:]
        v[...,0] *= -100/zero[:,None,None,None,0]
        if seed==1121: print("N minimum grid air",v[0,1,2,:,0].min())
        for budget in ((.9,1.,1.2,1.4) if seed==1121 else (.9,)):
            f,n = [np.stack([stats.crossing(v[:,i,arm],budget)[:,1] for i in (0,1)]) for arm in (0,2)]
            gap = f-n
            change = gap[1]-gap[0]
            print(seed,budget,"gap change", stats.summary(change),"negative",np.mean(change[1:]<0),
                  "new gap",stats.summary(gap[1]),"F change",stats.summary(f[1]-f[0]),"N change",stats.summary(n[1]-n[0]))


if __name__=="__main__":
    main()
