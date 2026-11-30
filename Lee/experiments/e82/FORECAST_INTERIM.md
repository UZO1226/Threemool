# e82: Fresh forecast preparation, intermediate record

The fresh seed5 through9 next DO residual models and their admission results
were independently reconstructed on held captured training states. The upper
rule was then applied and independently reconstructed on the same partitions.
The table is not an agent comparison or a final holdout result.

| Policy seed | Original coverage | Original missed events | Persistence missed events | Upper coverage | Upper missed events | Upper false alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 95.3325% | 29 | 47 | 98.5350% | 11 | 3205 |
| 6 | 95.0435% | 42 | 51 | 98.5479% | 13 | 2797 |
| 7 | 95.0517% | 45 | 55 | 98.6137% | 19 | 3651 |
| 8 | 94.9988% | 22 | 12 | 98.5585% | 1 | 2960 |
| 9 | 94.6487% | 51 | 50 | 98.5714% | 18 | 4133 |

Original seed8 and seed9 fail both the95% upper coverage and persistence miss
criteria. The pre-existing upper rule admits all five, and its independent
audit passes. Persistence dominance is built into the upper rule, and its
false alarms are substantial. This does not establish improved closed loop
NH4 or DO quality. Policy fitting and registered equal-air comparisons remain
in progress. The test41 interval has not been evaluated.

The fresh shield implementation was also compared with the historical e78
shield on852 held seed5 observations using identical models and parameters.
Actions and upper forecasts matched exactly. This is a software parity check,
not evidence of policy improvement.

The fitted forecast models, audits and process logs are retained in the
approved private draft release asset811260307. Its remote SHA256 is
56db231ee3a245face27855bf95e1989e5f79106fea5cbb91e5bb0da5f4bda29.
The archive excludes source DARROW data and capture arrays.
