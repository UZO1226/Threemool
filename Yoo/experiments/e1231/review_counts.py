"""Count within-day and period-level directions from the original closed-loop archives."""
from transfer import METRICS, collect

days = collect()
levels = days.groupby(['world','period','group','method'])[METRICS].mean()
daily = days.set_index(['world','period','group','day','method'])[METRICS]
for a,b in [('full_ensemble','full_members'),('full_ensemble','frozen_ensemble'),('full_ensemble','prior'),
            ('full_ensemble','record'),('frozen_ensemble','frozen_members')]:
    x,y = [levels.xs(name,level='method') for name in (a,b)]
    print(a,b,(x<y).sum().to_dict(),'save1%',(x.air<=.99*y.air).sum(), 'NH4 range', (x.nh4-y.nh4).agg(['min','max']).tolist())
x,y = [daily.xs(name,level='method') for name in ('full_ensemble','full_members')]
print((x<y).groupby(['world','period','group']).sum())
