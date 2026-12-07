from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'e1255'))
import timing

out = Path(os.environ.get('E1256_OUT', timing.experiment.root/'e1256'))


class MeasurementPI(timing.ABAC):
    """Remove the change in target from the proportional increment."""
    def __call__(self, obs):
        if self.env.t and self.e is not None and len(self.e) == len(obs):
            # Express the preceding error relative to the current target.
            # Rebinding keeps shallow-copy previews independent.
            self.e = self.e - (self.sp - self.previous_target)
        action = super().__call__(obs)
        self.previous_target = self.sp
        return action


def check_step():
    from copy import copy
    for initial, expected_old, expected_new in [(5000,3320,4520),(1000,0,520)]:
        env = SimpleNamespace(t=0,x={'air':np.array([[initial]])})
        obs = np.array([[3.2]])
        for control,expected in [(timing.ABAC,expected_old),(MeasurementPI,expected_new)]:
            pi = control(env,3.2,4000,1600)
            env.t = 0
            pi(obs)
            env.t = 1
            probe = copy(pi)
            probe.sp = 3.5
            probe(obs)
            np.testing.assert_allclose(probe.air,[expected],atol=1e-9)
            np.testing.assert_array_equal(pi.air,[initial])
            np.testing.assert_array_equal(pi.e,[0])
            pi(obs)
            np.testing.assert_array_equal(pi.air,[initial])


if __name__ == '__main__':
    if len(sys.argv) == 3:
        timing.run(*sys.argv[1:],control_type=MeasurementPI,destination=out)
    else:
        check_step()
        out.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = [pool.submit(subprocess.run,[sys.executable,__file__,world,arm],check=True)
                     for world,arm in product(timing.experiment.WORLDS,'MELG')]
            for task in tasks:
                task.result()
