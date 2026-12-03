"""Verify descriptive checks of zero durations, signed errors and daily ranks."""
from pathlib import Path
import pandas as pd

here = Path(__file__).resolve().parent
daily = pd.read_csv(here/'daily.csv')
rows = []
for (world,metric), x in daily.groupby(['world','metric'],sort=False):
    ranks = x[['model','actual']].rank(method='average')
    rows.append(dict(world=world,metric=metric,days=len(x),zero_days=sum(x.actual==0),
                     zero_mae=x.actual.abs().mean(),model_mae=(x.model-x.actual).abs().mean(),
                     bias=(x.model-x.actual).mean(),rho=ranks.model.corr(ranks.actual)))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(here/'review_levels.csv',index=False)
