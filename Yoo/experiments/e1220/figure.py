"""Render excess duration differences in original concentration units."""
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
out=Path(os.environ.get('E1220_OUT','/home/jio/fcsrl_src/results/e1220'))
tables=Path(os.environ.get('E1220_TABLES',here))
fig,axes=plt.subplots(2,2,figsize=(9,5.6),sharey='col',layout='constrained')
for row,world in enumerate(('v11','past148')):
    for col,metric in enumerate(('nh4','do')):
        ax=axes[row,col]
        for group,color in [('even','#11756a'),('odd','#bc4d23')]:
            with np.load(out/f'{world}_{group}_full_{metric}.npz') as z:
                delta=1425*(4*z['ensemble_count']-z['member_count'])/z['member_n']
                ax.step(z['grid'],delta,where='post',lw=1.4,label=group.title()+' seeds',color=color)
        ax.axhline(0,color='0.3',lw=.8,ls=':')
        ax.set_title(world+' / '+metric.upper(),loc='left')
        ax.set_xlabel('Threshold (mg N/L)' if metric=='nh4' else 'Threshold (mg O₂/L)')
        if col==0: ax.set_ylabel('Difference (min/day)')
axes[0,1].legend(frameon=False)
fig.savefig(tables/'duration.png',dpi=160)
