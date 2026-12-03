"""Separate training-range extrapolation from ranking and closed-loop control failures."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e558 import preview

reg = preview.reg
PROJECT = "e559_in_range_regression"
NAMES = ("nh","do","nh_change","do_change","previous_flow","flow_drop","early_volume",
         "start_step","base45","allowed45","low_flow","high_minus_low","inherited_minus_low")


class TrainingRange:
    def __init__(self,histories):
        super().__init__(histories)
        self.largest = {}

    def fit_data(self,x,y,days):
        return reg.fit(x,y,days),x.min(axis=0),x.max(axis=0),len(np.unique(days))

    def predict(self,ctx,slot,directions,prior,x,date,blocked,flows=None):
        self.day,self.slot,self.world = date,slot,0
        return super().predict(ctx,slot,directions,prior,x,date,blocked,flows)

    def forecast(self,bundle,x):
        model,low,high,n = bundle
        bounded = np.clip(x,low,high)
        estimate,mean = super().forecast(model,bounded)
        original,_ = super().forecast(model,x)
        center,scale,_,slope = model
        coefficient = slope.reshape(len(x),3,2,4)
        shift = (x-bounded)/scale*(coefficient[:,2,1,0]-coefficient[:,1,1,0])
        difference = (original[2,1,0]-original[1,1,0])-(estimate[2,1,0]-estimate[1,1,0])
        np.testing.assert_allclose(shift.sum(),difference,rtol=1e-10,atol=1e-6)
        j = np.argmax(abs(shift))
        key = self.day,self.slot,reg.rp.WORLDS[self.world]
        if key not in self.largest or abs(difference)>abs(self.largest[key]["shift"]):
            self.largest[key] = dict(day=self.day,slot=self.slot,donor=key[-1],days=n,shift=difference,
                                     feature=NAMES[j],value=x[j],min_train=low[j],max_train=high[j],
                                     train_sd_used=scale[j],feature_shift=shift[j])
        self.world += 1
        return estimate,mean


class Sensor(TrainingRange,reg.Predictor):
    pass


class Preview(TrainingRange,preview.Predictor):
    pass


def collect(root):
    for field in ("metrics","forecasts","decisions","matched","ranges"):
        items = []
        for name,source in (("sensor",reg.HERE),("preview",preview.HERE)):
            d = pd.concat([pd.read_csv(root/(PROJECT+"_"+name)/f"s{s}"/f"{field}.csv").assign(seed=s)
                           for s in range(10,15)])
            if field=="forecasts":
                keys = ["seed","stage","world","day","member","slot"]
                old = pd.read_csv(source/"forecasts.csv").set_index(keys).sort_index()
                current = d.set_index(keys).sort_index()
                np.testing.assert_array_equal(old.index,current.index)
                for col in ("flow","air","nh","near_air","near_nh","mean_air","mean_nh"):
                    np.testing.assert_allclose(old[col],current[col],rtol=0,atol=1e-8)
            items.append(d.assign(inputs=name))
        tables = pd.concat(items)
        tables.to_csv(HERE/f"{field}.csv",index=False)
        if field=="forecasts":
            pd.concat([reg.errors(d).assign(inputs=d.inputs.iloc[0]) for d in items]).to_csv(HERE/"accuracy.csv",index=False)
        if field=="metrics":
            tables.groupby(["seed","inputs","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            pd.concat([reg.rp.policies.guard.six_conditions(d.rename(columns={"saving":"saving_pct"})).assign(inputs=d.inputs.iloc[0]) for d in items]).to_csv(HERE/"six_conditions.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    if a.seed is None:
        collect(a.root)
    else:
        for name,model,policy in (("sensor",Sensor,reg.Controller),("preview",Preview,preview.Controller)):
            dest = PROJECT+"_"+name
            fitted = reg.run(a.root,a.seed,a.pilot,dest,model,policy,("last","both"))
            if not a.pilot:
                pd.DataFrame(fitted.largest.values()).to_csv(a.root/dest/f"s{a.seed}"/"ranges.csv",index=False)
