"""Check fit manifests, per-step errors and boundary corrections on archived paths."""
import hashlib
import json
import numpy as np
from drift import old, allowed_days

root = old.root
days = allowed_days()
for world, folder in old.WORLDS.items():
    if world == 'v11':
        manifest = json.loads((root/'e50/main/manifest.json').read_text())
        digest = manifest['input_sha256']['surrogate.pkl']
        fit = json.loads((folder/'data_manifest.json').read_text())['splits']['train']
    else:
        manifest = json.loads((folder/'manifest.json').read_text())
        digest = manifest['hashes']['surrogate.pkl']
        fit = manifest['train']
    assert hashlib.sha256((folder/'surrogate.pkl').read_bytes()).hexdigest()==digest
    with np.load(root/f'e1222/{world}.npz') as res, np.load(root/f'e1221/{world}.npz') as src:
        np.testing.assert_equal(res['days'],np.repeat(days,5))
        residual = np.diff(res['direct'],axis=1,prepend=0)
        periods = [part.mean() for part in np.split(residual,[24,48,72],axis=1)]
        raw = (src['native']-src['measured']).cumsum(1)
        clipped = res['feedback']
        print(world, 'fit',len(fit),fit[0],fit[-1], 'overlap',len(set(days)&set(fit)),
              'step residual', residual.mean(),'periods',periods,
              'positive days',sum(residual.reshape(33,5,95).mean((1,2))>0),
              'end feedback / raw along same paths / boundary difference',
              clipped[:,-1].mean(),raw[:,-1].mean(),(clipped-raw)[:,-1].mean())
