import numpy as np
from pathlib import Path
root=Path('/home/jio/fcsrl_src/results/e1340')
files=[np.load(root/f'fold{i}.npz') for i in range(3)]
p=np.concatenate([z['paths'] for z in files],axis=2)
vol=np.concatenate([z['commands'] for z in files],axis=1).sum(-1)
days=np.concatenate([z['dates'] for z in files]); u=np.concatenate([z['u'] for z in files])
for m in range(2):
    for label, flag in [('nh4',p[:,m,...,0]>4),('do',(p[:,m,...,2:]>2).any(-1))]:
        delta=flag[2].astype(int)-flag[0]; changed=(delta!=0).any(1)
        print(m,label,'new/resolved', (delta>0).sum(),(delta<0).sum(),'windows/days',changed.sum(),len(set(days[changed])),'folds',delta.reshape(3,-1).sum(1)*15/189)
        if label=='nh4': print(list(zip(days[changed],u[changed])))
    event=(p[0,m,...,2:]>2).any((1,2));change=vol[2]-vol[0]
    print('volume change held DO events/other',event.sum(),change[event].mean(),change[~event].mean())
