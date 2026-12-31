# Phase 8.1 · Refinement reliability

Use the [Phase 8 example](refinement.md) to construct `result`. Each group
keeps its original detection, all raw fit paths and a quality assessment.

```python
for ref in result.candidates:
    q = ref.quality
    print(q.reliability, q.reasons, q.validation)
    print(q.blind, q.fixed, q.once, q.iterative)
    parameters = ref.preferred
    print(parameters.candidate, parameters.duration_hours)
    print(q.uncertainty)
```

Only `RELIABLE` selects the primary refined parameters. All other states
return the original peak by identity. The quality record always describes
the refinement attempt, even when the original peak is preferred. Keep the
blind rank, threshold decision and search calibration from the handoff.
A stable box can describe a noise fluctuation.

## What changes between stages?

1. **Blind** records the original peak, including its original formal S/N.
2. **Fixed** estimates a signed depth at the same timing and duration on
   the first candidate-aware reconstruction. Upward excursions are allowed.
3. **Once** searches the first grid on those same local data. Membership
   inside and outside the box can change. The optimizer seeks positive S/N.
4. **Iterative** records the last fit after updating windows and baselines.
   Missing stages stay missing. The first fit may also be the last.

Compare successive stages only on pairs where both exist. Blind-to-fixed
changes include different data support, weighting and reference estimates.
Only the fixed-to-once comparison holds the input local reconstruction
constant. Event counts and in-box sample counts accompany each stage.
Wrong-ephemeris controls start at the fixed stage because no blind peak
was measured at the imposed timing.

## Support and predictive validation

Each final-iteration window records the original estimated coverage and
before/after sample counts. A usable window with exactly the minimum
side count or under 80% coverage is marked limited. Rejections distinguish
an absent side, both absent, inadequate counts, partial coverage, gaps
or edges, and invalid baselines. A diagnostic probe expands the search
radius by 50% with the original half-period, segment and gap limits.
`expanded_usable` measures geometric eligibility only. No expanded fit
can replace the primary fit.

The validation procedure holds out each supported first-iteration cycle,
then refits one grid from the blind prediction using all remaining cycles.
The excluded cycle has its own local baseline. Its signed depth is measured
at the predicted timing and duration. Training depth and held-out depth
are joined to final events by cycle. This check is conditional on the blind
selection and is sensitive to the initial mask. It cannot establish
independent detection significance.

By default two cycles cannot support a training fit after exclusion.
Above `validation_limit` (default 32, maximum 64, zero disables refits),
skip the entire quadratic comparison. Incomplete predictions, too few
events and budget skips are distinct from successful validation. All
supported events still receive local diagnostics when measurable.

## Error estimates and safeguards

Event depths use local weighted sidebands. Residual scatter is 1.4826
times the median absolute deviation. The approximate standard error of a
median uses the larger of this scatter and the median sample error times
the square root of π/(2N). The linear model propagates the two anchor
errors in quadrature with their interpolation weights. The constant model
uses the pooled sidebands. The reported evidence fraction normalizes
squared positive local depth-to-error ratios across measurable events.

Combine event baseline errors in quadrature using each event's fraction
of in-box precision. Use duration-bin scatter scaled by the quadrature
sum of those fractions as a floor on formal depth error, then add the
baseline term in quadrature. Report the full configuration depth range
separately. These approximations ignore shared errors between sideband
and baseline estimates, cross-event correlations and optimization bias.
They do not produce calibrated confidence intervals.

The version 1.1.0 policy uses conservative diagnostic thresholds.

- Missing fits return unsupported for support or baseline failure and
  indeterminate for other failures. Missing event measurements also prevent
  a reliable rating.
- Changes in usable cycles take precedence over apparent convergence.
  At the iteration limit, a reversal in any of the last two parameter
  updates flags possible oscillation. A relative S/N change within 0.5%
  and a last parameter change within twice the configured tolerance flag
  a plateau. Otherwise a moved grid parameter identifies a boundary hit
  on this three-point grid. Remaining cases retain the limit flag.
- Unstable flags include changed support, oscillation, cumulative timing
  drift over half an original duration, one event contributing over 80%
  of evidence, standardized depth residual RMS above three (N−1 divisor),
  or a configuration range over three combined errors.
- Other nonconverged fits, incomplete validation, nonpositive held-out
  depths, marginal usable windows, missing duration precision or missing
  configuration comparisons limit reliability. Flags are heuristics for
  parameter use. No detection is promoted or rejected.

## Acceptance and reproduction

Run `make reliability REFINEMENT_WORKERS=4` with the locked environment.
The archive step can fetch checksum-pinned products. Outputs go to
`benchmarks/cache/reliability/`. Compare `report.json` with the
[recorded report](../benchmarks/v8/report.json). The command fails on
incomplete seed cohorts, lost paired timing matches, missing catalog
matches or failed fallback. Raw JSONL includes machine-specific times.
The report omits timing and records configuration and NumPy version.
Use `make check` for offline verification.

The simulation replays the same 120 injections and 60 noise controls per
mission as Phase 8. These are regression cohorts. The 11 archive products
include ten known references and 16 Cyg A. Evaluation products remain
excluded. The independent WASP-5 and WASP-121 observations come from
earlier validation runs and are now also pinned in offline regression.

| Primary outcome | Kepler | TESS |
| --- | ---: | ---: |
| Initially matched, supported timing retained | 58/58 | 51/51 |
| Preferred timing matches across injections | 58/120 | 54/120 |
| Injection primaries using refined parameters | 37/120 | 17/120 |
| Noise primaries using refined parameters | 9/60 | 12/60 |
| Noise depths increasing from blind to fixed | 32/60 | 30/54 |
| Noise S/N increasing from fixed to once | 22/60 | 26/54 |
| Noise depths increasing from blind to final | 39/60 | 34/54 |
| Paired depth errors within one formal error | 13/58 | 16/51 |
| Paired depth errors within one combined error | 18/58 | 18/51 |
| Paired depth errors within two combined errors | 42/58 | 40/51 |

All ten catalog timing matches survived. The 17 unsupported TESS injection
primaries had 42 predicted windows, including 20 one-sided, three partial,
four gap or edge and 15 fully supported. Expansion recovered zero extra
windows. Fallback preserved the three originally correct unsupported
primaries. Preferred timing matches anywhere among five stayed at 65/120
and 61/120 respectively.

The combined error covers only 36 of 109 paired injections at one error
width. Treat it as a sensitivity diagnostic. Noise passed the reliability
checks in 21 of 120 trials. Neither this fraction nor reinforcement frequency
estimates the false alarm probability of the search. Any future change
to detection decisions requires independent end-to-end calibration.
Phase 9 remains outside this stage.
