import numpy as np


def features(trace,starts):
    """Sensors available before the first trial transition, same precision as env.obs()."""
    index=np.arange(len(starts))
    now=trace[index,starts-1,1:].astype(np.float32).astype(float)
    past=trace[index,starts-7,1:].astype(np.float32).astype(float)
    volume=.25*trace[index[:,None],starts[:,None]+np.arange(-6,0),0].sum(1)
    return np.column_stack((now,now-past,volume,starts))
