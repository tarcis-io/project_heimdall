# Phase 12 · Deterministic transit characterization

Use this stage to inspect a fitted transit and extrapolate its center
and contacts under a circular, constant-period model. A prediction is
conditional on the selected candidate, including its period alias and
assumed geometry. It carries no confirmation or rejection decision.

## Inputs and outputs

Pass a Phase 10.1 `TransitAssessment` and a strictly increasing tuple of
integer cycles. Cycle zero refers to the fitted epoch in BJD TDB.
Negative cycles precede it. The default requests only cycle zero.

```python
from heimdall.engine import characterize_candidates, characterize_transit

# modeled is the ModelingAssessment returned by assess_candidates.
batch = characterize_candidates(modeled, (-1, 0, 10))
for item in batch.candidates:
    print(item.source.fit.status, item.source.geometry, item.source.parameters)
    if item.prediction is None:
        continue
    prediction = item.prediction
    print(prediction.duration_hours, prediction.timing_uncertainty)
    for contact in prediction.contacts:
        print(contact.cycle, contact.center, contact.center_sigma_seconds)
```

The batch retains the original vetting result at `batch.source.vetting`.
The assessment retains the observed candidate depth, event and sample
counts, fit warnings, constraint classifications, calibration status,
competing modes and sensitivity experiments. Examine these alongside
the prediction. A failed or unsupported physical fit produces
`prediction=None`. The original candidate remains available.

## Deterministic geometry and timing

For radius ratio k, impact parameter b and scaled axis a, the outer
and inner tangencies have projected separations 1+k and 1−k. For a
separation s, the time between symmetric contacts in hours is

```text
T(s) = 24 P / π × asin(sqrt((s² − b²) / (a² − b²)))
```

P is in days. The duty fraction is T(1+k)/(24 P). A positive full
phase requires b < 1−k. Otherwise inner contact times, full duration
and ingress duration are unavailable. For full transits, ingress and
egress each last half the difference between outer and inner durations.
These are geometric times before exposure integration. An ambiguous
assessment can still yield a particular best-fit geometry.

Cycle n has center E+nP. With the fitted period and epoch covariance C,
the local center variance in days squared is

```text
C[E,E] + 2 n C[P,E] + n² C[P,P]
```

The reported standard deviation is in seconds. Missing or invalid
covariance leaves it absent. Fit warnings mark the local estimate
unreliable. Even a clean covariance remains uncalibrated. This estimate
omits timing variations, aliases, model uncertainty and alternate modes.
No calibrated observing window or contact uncertainty is supplied.

## Experimental inference

```python
# posterior is the output of infer_strategy for this exact assessment.
item = characterize_transit(assessment, (0, 10), inference=posterior)
print(item.posterior_state, item.grazing_mass)
```

| State | Meaning |
| --- | --- |
| disabled | No result was provided. The stage never runs a sampler. |
| failed | The final attempt failed. Grazing mass is unknown. |
| experimental | The final attempt returned estimates and a diagnostic grazing mass. |

The caller can inspect all attempts, refits, convergence failures and
parameter reliability at `item.inference`. A successful fallback preserves
the primary failure. Use the same in-memory assessment object to prevent
mixing evidence across candidates. The batch accepts one inference slot
per assessment, with `None` for skipped candidates. Invalid associations,
missing attempts and claims of calibrated or release-eligible evidence
raise `InvalidInput`. The deterministic calculation never substitutes a
posterior median, fills a missing uncertainty with zero or ranks candidates.

## Reproduction and acceptance

Run `make -s phase12 > /tmp/phase12.json` from the checkout. It uses local
TESS and Kepler products, the locked uv environment and the same seeds
and observation builders as Phase 11.3. The [baseline manifest](../benchmarks/v12/baseline.sha256)
pins every Phase 11.3 benchmark file. The [report](../benchmarks/v12/report.json)
contains the individual results and group summaries.

Eight checks require an unchanged baseline, complete ordered cases,
identical deterministic predictions, retained provenance, correct
withholding, both inference outcomes, fit support consistent with
prediction availability and no numerical sampler failures. A failure
returns a nonzero exit status. These are software acceptance criteria.
They do not certify timing precision, detection reliability or calibrated
intervals.

The benchmark runs each assessment with inference disabled and again
with an actual sampler result. Two selected simulations (7 and 306)
use the Phase 11.3 standard budget of two chains, 640 warmup and 5,000
retained draws each. The other cases use the short screen of two chains,
16 warmup and 32 retained draws each to exercise failure handling.
Counts reflect this deliberate selection and cannot estimate production
convergence rates.

| Inputs | Predictions | Largest absolute cycle +10 center error |
| --- | ---: | ---: |
| Selected resolved simulations | 2/2 | 83.1 s |
| Grazing simulations | 2/2 | 614.2 s |
| Archive fits | 11/12 | Unknown |
| Blind injections into mission light curves | 6/6 | 37.8 s |
| Additional raw-flux injections | 8/8 | 212.3 s |
| Unmodified controls | 1/2 | Unknown |

The injected center closest to the fitted reference epoch defines
the comparison cycle. Each ephemeris then advances by ten of its own
periods. These extrapolation errors use injection truth. They do not
measure future observed transit times. The two injection sets reuse
16 Cyg A and pi Men, limiting the diversity of stellar variability.

All 32 pairs preserved the same deterministic result. Both longer
simulations supplied experimental evidence. The remaining 30 attempts
failed their diagnostics or lacked support. AI Phe lacked sufficient
support and the unmodified 16 Cyg A fit reached its iteration limit.
The unmodified pi Men control produced a fit, illustrating why a
prediction alone cannot establish a planet detection.

Of the 30 predictions, 21 had unreliable timing errors, eight had
uncalibrated timing errors and one lacked a usable covariance. No
posterior-dependent scientific release is authorized by this stage.
Phase 13 remains outside its scope.
