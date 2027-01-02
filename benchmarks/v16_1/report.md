# Phase 16.1 validation

78 trials. Automatic release disabled.

| Population | Trials | Matches | Retained | Follow-up |
|---|---:|---:|---:|---:|
| binary | 4 | — | 5 | 1 |
| inverted | 2 | — | 1 | 1 |
| multi | 8 | 10/16 | 10 | 6 |
| multiple | 2 | 4/5 | 4 | 2 |
| native | 16 | 1/12 | 2 | 0 |
| null | 10 | — | 1 | 0 |
| primary | 2 | 2/2 | 2 | 2 |
| randomized | 2 | — | 0 | 0 |
| real | 16 | 8/16 | 12 | 6 |
| single | 16 | 10/16 | 11 | 8 |

![Recovery by stage](stages.svg)

| Split | Metric | Independent hosts | Estimate | Decision |
|---|---|---:|---:|---|
| validation | real | 4 | 0.75 | inconclusive |
| validation | catalog | 0 | unavailable | inconclusive |
| validation | grazing | 3 | 0.6667 | inconclusive |
| validation | shallow_single | 2 | 0.5 | inconclusive |
| validation | shallow_secondary | 2 | 0 | inconclusive |
| validation | purity | 7 | 0.8571 | inconclusive |
| validation | null_detection | 3 | 0 | inconclusive |
| validation | null_follow | 3 | 0 | inconclusive |
| validation | period | 9 | 9.607e-05 | inconclusive |
| validation | duration | 9 | 0.1642 | inconclusive |
| validation | coverage_0.68 | 9 | 0.7778 | inconclusive |
| validation | coverage_0.9 | 9 | 0.8889 | inconclusive |
| validation | coverage_0.95 | 9 | 1 | inconclusive |
| holdout | real | 4 | 0.25 | inconclusive |
| holdout | catalog | 2 | 0 | inconclusive |
| holdout | grazing | 2 | 0 | inconclusive |
| holdout | shallow_single | 2 | 1 | inconclusive |
| holdout | shallow_secondary | 2 | 0.5 | inconclusive |
| holdout | purity | 8 | 0.7778 | inconclusive |
| holdout | null_detection | 3 | 0.3333 | inconclusive |
| holdout | null_follow | 3 | 0 | inconclusive |
| holdout | period | 7 | 0.0003488 | inconclusive |
| holdout | duration | 7 | 0.1186 | inconclusive |
| holdout | coverage_0.68 | 7 | 0.5 | inconclusive |
| holdout | coverage_0.9 | 7 | 0.875 | inconclusive |
| holdout | coverage_0.95 | 7 | 1 | inconclusive |

## Interval coverage

![Depth interval coverage by split](depth.svg)

The numerator counts intervals containing the injected truth. The denominator includes only available intervals for matched injections. Each row pools simulations and real-star injections. The JSON separates them.

| Split | Parameter and method | 68% | 90% | 95% |
|---|---|---:|---:|---:|
| validation | depth/block | 5/9 | 6/9 | 6/9 |
| validation | depth/event | 7/9 | 8/9 | 8/9 |
| validation | depth/hierarchical | 7/9 | 9/9 | 9/9 |
| validation | depth/student | 7/9 | 8/9 | 9/9 |
| validation | duration/delta | 6/8 | 7/8 | 8/8 |
| validation | epoch/covariance | 6/8 | 6/8 | 7/8 |
| validation | future_10/timing | 4/6 | 5/6 | 5/6 |
| validation | impact/covariance | 5/8 | 6/8 | 6/8 |
| validation | period/covariance | 3/8 | 6/8 | 6/8 |
| validation | radius_ratio/covariance | 6/8 | 6/8 | 6/8 |
| validation | scaled_axis/covariance | 6/8 | 6/8 | 6/8 |
| holdout | depth/block | 2/8 | 2/8 | 3/8 |
| holdout | depth/event | 3/8 | 7/8 | 8/8 |
| holdout | depth/hierarchical | 4/8 | 8/8 | 8/8 |
| holdout | depth/student | 4/8 | 7/8 | 8/8 |
| holdout | duration/delta | 5/7 | 6/7 | 6/7 |
| holdout | epoch/covariance | 4/7 | 6/7 | 7/7 |
| holdout | future_10/timing | 5/5 | 5/5 | 5/5 |
| holdout | impact/covariance | 4/7 | 5/7 | 6/7 |
| holdout | period/covariance | 4/7 | 5/7 | 5/7 |
| holdout | radius_ratio/covariance | 6/7 | 6/7 | 6/7 |
| holdout | scaled_axis/covariance | 6/7 | 6/7 | 6/7 |

## Execution

0 failed trials, 0 unsupported baseline removals and 8 paired replays. The exact replay fraction was 1.0.

12 of 12 deep attempts failed diagnostics. The separate matched-prior simulation had 0 eligible runs out of 2.

Aggregate worker time was 585.0 seconds. Peak worker memory was 288.8 MiB.

Conditional on the selected population and search budget. Catalog labels are incomplete. Transformed observations are stress tests. Short chains cannot certify posterior calibration.
