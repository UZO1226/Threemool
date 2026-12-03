"""Check which outcomes and observations a saved weekly policy can use."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from retrain import HERE,Controller,prior,native,weekly


def verify(root):
    bank,cuts,_ = prior.nearby.load(root)
    features,_ = native(root,bank)
    receipts = []
    path = root/"e683_retrained_controllers/native_controllers.npz"
    dates = bank.frame.day.to_numpy(dtype="datetime64[D]")
    with np.load(path) as archive:
        for cut,rows in bank.frame.groupby(cuts).indices.items():
            trained = (bank.frame.stage.to_numpy()=="fit") & (dates+np.timedelta64(1,"D")<np.datetime64(cut))
            altered = SimpleNamespace(frame=bank.frame,base=bank.base.copy(),delta=bank.delta.copy())
            altered.base[~trained] = np.nan
            altered.delta[~trained] = np.nan
            run,_,models = weekly(altered,features,cuts,bank.frame,rows)
            pristine = Controller.restore(archive,"native_"+cut)
            for k,v in vars(pristine).items():
                np.testing.assert_array_equal(v,getattr(models[cut],k))
            chosen = run.arm.to_numpy()
            np.testing.assert_array_equal(chosen,pristine.follow(len(rows),lambda r,b,k:features[rows[r],b,:k]))
            changed = []
            for prefix,divisor in ((5,4),(10,2)):
                # Replace subsequent readings by those of another row in this evaluation cohort.
                def sensor(r,b,k):
                    values = features[rows[r],b,:k].copy()
                    if k>prefix:
                        values[:,prefix:] = features[rows[(r+1)%len(rows)],b,prefix:k]
                    return values
                test = pristine.follow(len(rows),sensor)
                np.testing.assert_array_equal(test//divisor,chosen//divisor)
                changed.append(int((test!=chosen).sum()))
            receipts.append(dict(cutoff=cut,rows=len(rows),masked_outcomes=(~trained).sum(),
                                 changed_after45=changed[0],changed_after60=changed[1]))
    out = pd.DataFrame(receipts)
    assert out.rows.sum()==1200 and out.changed_after45.sum()>0 and out.changed_after60.sum()>0
    out.to_csv(HERE/"native_information.csv",index=False)
    print(out[["rows","changed_after45","changed_after60"]].sum().to_string())


if __name__=="__main__":
    verify(Path(sys.argv[1]))
