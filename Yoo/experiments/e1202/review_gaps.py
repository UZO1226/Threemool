"""Check NH4 level gaps, proportional changes and command disagreements from saved paths."""
import numpy as np
from swap import PREFIXES, dates, estimates, original_meter, path, read_days


def main():
    group,mask = dates(148)
    days = group[mask]
    meter = original_meter(days)
    for world in PREFIXES:
        values = {}
        for actor in PREFIXES:
            for scorer in (0,*PREFIXES):
                values[actor,scorer] = np.stack([read_days(path(actor,scorer,world,s),days,meter) for s in range(10,15)])
        for scorer in (0,*PREFIXES):
            gap = values[108,scorer]-values[148,scorer]
            print(world,scorer,"NH gap",estimates(gap,days)[1].round(3))
            if scorer:
                print("NH reduction (%), actor 108/148",
                      [round(100*(1-values[a,scorer][:,:,1].mean()/values[a,0][:,:,1].mean()),2) for a in PREFIXES])
        for actor in PREFIXES:
            print("negative NH seed means",actor,((values[actor,108]-values[actor,148]).mean(1)[:,1]<0).sum())
        diffs=[]
        for seed in range(10,15):
            with np.load(path(148,108,world,seed)) as x,np.load(path(148,148,world,seed)) as y:
                diffs.append(abs(x["air"]-y["air"]))
        delta=np.concatenate(diffs)
        for cutoff in (0,1):
            print("air difference >",cutoff,"first/all", (delta[:,0]>cutoff).mean(),(delta>cutoff).mean())
if __name__=="__main__":
    main()
