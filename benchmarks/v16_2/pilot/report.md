# Phase 16.2 · pilot

46 trials. Holdout sealed. Automatic release disabled.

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
| inverted | 2 | — | 1 | 0 |
| native | 6 | 1/4 | 1 | 0 |
| randomized | 2 | — | 0 | 0 |
| real | 36 | 21/36 | 31 | 16 |

| Input | Expected SNR | Matched | Independent hosts | 95% bounds |
|---|---|---:|---:|---|
| archive | low | 8.3% | 6 | 0.0%–48.3% |
| archive | moderate | 66.7% | 4 | 24.5%–100.0% |
| archive | high | 88.9% | 6 | 48.9%–100.0% |

## Losses and uncertainty

Loss labels describe the first observed discrepancy. A harmonic or competing native candidate alone cannot establish the cause.

**Archive**

| Outcome | Injections |
|---|---:|
| epoch mismatch | 4 |
| harmonic | 2 |
| no top peak | 7 |
| recovered | 21 |
| retention | 2 |

**Validation**

| Student depth interval | Training hosts | Covered / available | Matched injections |
|---|---:|---:|---:|
| 68% | 2 | 5 / 7 | 7 |
| 90% | 2 | 6 / 7 | 7 |
| 95% | 2 | 7 / 7 | 7 |

## Bayesian comparison

| Strategy | Converged | Seconds |
|---|---:|---:|
| automatic | 0/5 | 29.3 |
| differential_evolution | 1/5 | 16.9 |
| metropolis | 0/5 | 17.0 |
| nested | 1/5 | 252.5 |
| tempered | 2/5 | 34.4 |
| umbrella | 0/5 | 49.9 |

### Additional matched-prior cases

| Strategy | Cases | Converged | Ranks available |
|---|---:|---:|---:|
| automatic | 20 | 1 | 1 |
| differential_evolution | 20 | 2 | 2 |

Ranks are conditional on convergence. The two development-star inference checks were selected after inspection and are excluded from certification.

Repeated injections share stars. Conditional coverage excludes unavailable measurements. Comparison methods share inference cases. No method is promoted.
