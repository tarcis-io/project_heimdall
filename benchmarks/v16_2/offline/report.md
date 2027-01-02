# Phase 16.2 · offline

279 trials. Holdout sealed. Automatic release disabled.

| Domain | Decision |
|---|---|
| engineering | passed |
| detection | inconclusive |
| characterization | inconclusive |
| bayesian | inconclusive |

![Completeness and calibration](report.svg)

Recovery pools the executed splits. The right panel shows validation only. Black lines indicate nominal coverage.

| Population | Trials | Matches | Retained | Follow-up |
|---|---:|---:|---:|---:|
| binary | 15 | — | 17 | 5 |
| inverted | 4 | — | 0 | 0 |
| multi | 23 | 30/46 | 31 | 23 |
| native | 16 | 1/12 | 2 | 0 |
| null | 38 | — | 0 | 0 |
| primary | 8 | 7/8 | 7 | 5 |
| randomized | 4 | — | 0 | 0 |
| real | 96 | 44/96 | 59 | 26 |
| single | 75 | 35/75 | 35 | 23 |

| Input | Expected SNR | Matched | Independent hosts | 95% bounds |
|---|---|---:|---:|---|
| archive | low | 6.8% | 16 | 0.0%–29.1% |
| archive | moderate | 62.5% | 6 | 27.0%–88.3% |
| archive | high | 81.8% | 15 | 56.7%–93.9% |
| simulation | low | 5.0% | 40 | 0.0%–16.5% |
| simulation | moderate | 40.0% | 25 | 20.0%–60.0% |
| simulation | high | 93.8% | 62 | 84.8%–98.5% |

## Losses and uncertainty

Loss labels describe the first observed discrepancy. A harmonic or competing native candidate alone cannot establish the cause.

**Archive**

| Outcome | Injections |
|---|---:|
| epoch mismatch | 12 |
| harmonic | 8 |
| no top peak | 18 |
| outside rank budget | 4 |
| recovered | 44 |
| retention | 10 |

Development regression only. No independent calibration claim.

**Simulation**

| Outcome | Injections |
|---|---:|
| epoch mismatch | 12 |
| harmonic | 7 |
| no top peak | 13 |
| outside rank budget | 7 |
| recovered | 72 |
| retention | 18 |

**Validation**

| Student depth interval | Training hosts | Covered / available | Matched injections |
|---|---:|---:|---:|
| 68% | 21 | 19 / 22 | 22 |
| 90% | 21 | 19 / 22 | 22 |
| 95% | 21 | 21 / 22 | 22 |

## Bayesian comparison

| Strategy | Converged | Seconds |
|---|---:|---:|
| automatic | 0/5 | 12.1 |
| differential_evolution | 0/5 | 7.6 |
| metropolis | 0/5 | 7.3 |
| nested | 1/5 | 312.8 |
| tempered | 0/5 | 12.6 |
| umbrella | 0/5 | 20.8 |

Repeated injections share stars. Conditional coverage excludes unavailable measurements. Comparison methods share inference cases. No method is promoted.
