"""Check the review on the raw nominal trajectories and the verified daily ceilings."""
import numpy as np
from joint import ROOT, OUT, dates


def main():
    with np.load(OUT/"joint.npz") as archive:
        for p in (108,148):
            calendar, keep = dates(p)
            ids = (5*np.flatnonzero(keep)[:,None]+np.arange(5)).ravel()
            targets = archive[f"p{p}_replay_targets"]
            observed = archive[f"p{p}_observed_targets"]
            print(p, "replay/observed NH4", targets[:,1].mean(), observed[:,1].mean(),
                  ">600", sum(targets[:,1]>600), "correlations",
                  [np.corrcoef(targets[:,i], observed[:,i])[0,1] for i in (1,2)])
            for index, arm in enumerate(("base","base_risk")):
                rows = []
                for seed in range(10,15):
                    file = ROOT/f"e139/main/prefix{p}/evaluated/seed_{seed}/{arm}_1000.npz"
                    with np.load(file) as z:
                        state = z["states"][ids]
                        metric = np.column_stack([z["air"][ids].sum(1)*.25,15*(state[:,:,0]>4).sum(1),
                                                  15*(state[:,:,2:]>2).any(2).sum(1)])
                    rows.append(metric.reshape(len(targets),5,3).mean(1))
                values = np.stack(rows)
                fail = values>targets+1e-7
                passed = ~fail.any(2)
                np.testing.assert_array_equal(passed,archive[f"p{p}_replay_native"][:,:,index])
                ratio = .99*values[:,:,0]/targets[:,0]
                air,water = fail[:,:,0],fail[:,:,1:].any(2)
                zero = targets[:,1]==0
                print(arm, "ratio all,pass,fail", [x.mean() if x.size else None for x in (ratio,ratio[passed],ratio[~passed])],
                      "each fail",fail.sum((0,1)), "exclusive air, water, both",
                      [(air & ~water).sum(),(water & ~air).sum(),(air & water).sum()],
                      "zero cap days, exact NH0, pass on zero",zero.sum(),(values[:,:,1]==0).sum(),passed[:,zero].sum(),
                      "all/none days",passed.all(0).sum(),(~passed).all(0).sum(),
                      "15,60",[(values<=targets+[0,m,m]+1e-7).all(2).sum() for m in (15,60)])
if __name__=="__main__":
    main()
