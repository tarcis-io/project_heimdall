"""Conservative review ordering for a single blind search and its descendants."""

from math import isfinite, remainder

from heimdall.core import (
    AdaptiveProfile,
    CandidateAssessment,
    CandidateEvidence,
    CandidatePriorities,
    CandidateProfiles,
    EphemerisState,
    EventWeighting,
    EvidenceNote,
    ExposureMode,
    Finding,
    GeometryState,
    InvalidInput,
    PosteriorState,
    PriorityPolicy,
    PrioritySource,
    ProfileState,
    RefinementResult,
    Reliability,
    ReviewQueue,
    TransitProfile,
    VettingResult,
)
from heimdall.core import EvidenceState as State
from heimdall.core import ScientificMeasurement as Measurement

_DEFAULT = PriorityPolicy()


def _join(
    source: PrioritySource, adaptive: tuple[AdaptiveProfile | None, ...] | None
) -> tuple[CandidateEvidence, ...]:
    """Walk back to the search. Never join candidates by approximate period."""
    profiles = source if isinstance(source, CandidateProfiles) else None
    vetted = (
        source.source.source.vetting
        if isinstance(source, CandidateProfiles)
        else source
    )
    refined = vetted.refinement if isinstance(vetted, VettingResult) else vetted
    handoff = refined.handoff if isinstance(refined, RefinementResult) else refined
    boxes = refined.candidates if isinstance(refined, RefinementResult) else ()
    diagnostics = vetted.candidates if isinstance(vetted, VettingResult) else ()
    folds = profiles.candidates if profiles else ()
    slots = adaptive if adaptive is not None else (None,) * len(folds)
    if (
        len(slots) != len(folds)
        or (isinstance(vetted, VettingResult) and len(diagnostics) != len(boxes))
        or (
            profiles
            and len(
                {
                    len(folds),
                    len(diagnostics),
                    len(profiles.source.candidates),
                    len(profiles.source.source.assessments),
                }
            )
            != 1
        )
    ):
        raise InvalidInput("Inconsistent evidence batch lengths")
    groups = handoff.search.groups
    if len({id(g) for g in groups}) != len(groups) or any(
        not g.members for g in groups
    ):
        raise InvalidInput("Expected distinct nonempty associations")
    links = {id(b.group): i for i, b in enumerate(boxes)}
    if len(links) != len(boxes) or not links.keys() <= {
        id(g) for g in handoff.selected
    }:
        raise InvalidInput("Refinement outside the selected associations or repeated")
    result = []
    for rank, g in enumerate(groups, 1):
        i = links.get(id(g))
        box = boxes[i] if i is not None else None
        v = diagnostics[i] if diagnostics and i is not None else None
        p = folds[i] if folds and i is not None else None
        a = slots[i] if slots and i is not None else None
        if v and v.source is not box:
            raise InvalidInput("Vetting does not match refinement")
        if p and profiles and v and i is not None:
            c = p.source
            preferred = v.source.preferred
            if (
                c is not profiles.source.candidates[i]
                or c.source is not profiles.source.source.assessments[i]
                or (c.source.fit.candidate, c.source.fit.duration_hours)
                != (preferred.candidate, preferred.duration_hours)
                or (c.inference and c.inference.source is not c.source)
                or (p.timing and p.timing.source is not c)
                or (a and a.reference is not p)
            ):
                raise InvalidInput("Mismatched scientific evidence")
        result.append(CandidateEvidence(rank, g, box, v, p, a))
    return tuple(result)


def _orbit(
    notes: list[EvidenceNote],
    stage: str,
    period: float,
    epoch: float,
    hours: float,
    other: tuple[float, float, float],
    policy: PriorityPolicy,
) -> None:
    """Epoch offsets wrap at the original period. Durations screen gross shifts only."""
    p, t, d = other
    ratio = p / period
    if abs(ratio - 1) > policy.period_fraction:
        alias = min(abs(ratio / r - 1) for r in (0.5, 2)) <= policy.period_fraction
        notes.append(
            EvidenceNote(
                "orbit",
                State.CONFLICT,
                f"{stage} {'harmonic alias' if alias else 'period shift'} ({ratio:.5g}x)",
            )
        )
    if abs(remainder(t - epoch, period)) * 24 > policy.center_durations * hours:
        notes.append(EvidenceNote("orbit", State.CONFLICT, f"{stage} epoch shift"))
    if abs(d / hours - 1) > policy.duration_fraction:
        notes.append(EvidenceNote("orbit", State.CONCERN, f"{stage} duration shift"))


def _depth(
    notes: list[EvidenceNote],
    stage: str,
    x: float,
    y: float,
    error: float,
    policy: PriorityPolicy,
) -> None:
    # Shared photons preclude an independent Gaussian difference test.
    limit = max(
        policy.depth_floor_ppm,
        policy.depth_fraction * abs(x),
        policy.error_multiple * error,
    )
    if abs(y - x) > limit:
        notes.append(
            EvidenceNote("depth", State.CONFLICT, f"{stage} changed by {y - x:.1f} ppm")
        )


def _profiles(
    e: CandidateEvidence,
    policy: PriorityPolicy,
    notes: list[EvidenceNote],
    values: list[Measurement],
) -> None:
    p = e.profile
    if not p:
        notes.append(
            EvidenceNote("profile", State.MISSING, "No characterization or profile")
        )
        return
    _physical(p, policy, notes, values)
    _timing(p, policy, notes, values)
    _folds(p, policy, notes, values)
    _adaptive(p, e.adaptive, policy, notes, values)


def _physical(
    p: TransitProfile,
    policy: PriorityPolicy,
    notes: list[EvidenceNote],
    values: list[Measurement],
) -> None:
    c = p.source
    fit = c.source.fit
    pred = c.prediction
    if pred:
        o = pred.orbit
        _orbit(
            notes,
            "Physical",
            fit.candidate.period_days,
            fit.candidate.epoch_bjd_tdb,
            fit.duration_hours,
            (o.period_days, o.epoch_bjd_tdb, pred.duration_hours),
            policy,
        )
        for label, value, unit in (
            ("period", o.period_days, "days"),
            ("epoch", o.epoch_bjd_tdb, "BJD TDB"),
            ("first to fourth contact", pred.duration_hours, "hours"),
            ("radius ratio", o.radius_ratio, "dimensionless"),
            ("impact parameter", o.impact, "stellar radii"),
        ):
            values.append(
                Measurement(
                    "physical",
                    label,
                    value,
                    unit,
                    "local covariance",
                    fit.uncertainty.value,
                )
            )
        geom = c.source.geometry
        if geom:
            grazing = o.impact + o.radius_ratio >= 1
            conflict = (geom.state == GeometryState.RESOLVED and grazing) or (
                geom.state == GeometryState.GRAZING and not grazing
            )
            state = (
                State.CONFLICT
                if conflict
                else State.AVAILABLE
                if geom.state == GeometryState.RESOLVED
                else State.UNCERTAIN
            )
            notes.append(EvidenceNote("geometry", state, geom.state.value))
        if fit.solution and fit.solution.warnings:
            notes.append(
                EvidenceNote(
                    "geometry", State.UNCERTAIN, ", ".join(fit.solution.warnings)
                )
            )
    else:
        notes.append(EvidenceNote("geometry", State.MISSING, fit.status.value))
    notes.append(
        EvidenceNote(
            "posterior",
            State.MISSING
            if c.posterior_state == PosteriorState.DISABLED
            else State.UNCERTAIN,
            c.posterior_state.value,
        )
    )
    if c.grazing_mass is not None:
        values.append(
            Measurement(
                "posterior",
                "grazing mass",
                c.grazing_mass,
                "fraction",
                "experimental sampling",
                "uncalibrated",
            )
        )


def _timing(
    p: TransitProfile,
    policy: PriorityPolicy,
    notes: list[EvidenceNote],
    values: list[Measurement],
) -> None:
    t = p.timing
    if t:
        timing_state = {
            EphemerisState.CALIBRATED: State.AVAILABLE,
            EphemerisState.UNSTABLE: State.CONCERN,
            EphemerisState.AMBIGUOUS: State.CONCERN,
            EphemerisState.INSUFFICIENT: State.MISSING,
        }.get(t.state, State.UNCERTAIN)
        notes.append(EvidenceNote("timing", timing_state, t.state.value))
        if t.ephemeris:
            ep = t.ephemeris
            center, sigma = ep.predict(0)
            values.append(
                Measurement(
                    "timing",
                    "cycle zero",
                    center,
                    "BJD TDB",
                    "linear covariance",
                    t.state.value,
                    sigma / 86400,
                )
            )
            values.append(
                Measurement(
                    "timing",
                    "period",
                    ep.period_days,
                    "days",
                    "linear covariance",
                    t.state.value,
                )
            )
            f = p.primary
            _orbit(
                notes,
                "Timing",
                f.period_days,
                f.epoch_bjd_tdb,
                f.duration_hours,
                (ep.period_days, center, f.duration_hours),
                policy,
            )
            if any(
                abs(x.shift_seconds)
                > max(
                    policy.center_durations * f.duration_hours * 3600,
                    policy.error_multiple
                    * max(x.physical_sigma_seconds or 0, x.refined_sigma_seconds),
                )
                for x in p.comparisons
            ):
                notes.append(
                    EvidenceNote("timing", State.CONFLICT, "Transit centers diverge")
                )
    else:
        notes.append(EvidenceNote("timing", State.MISSING, "No ephemeris assessment"))


def _folds(
    p: TransitProfile,
    policy: PriorityPolicy,
    notes: list[EvidenceNote],
    values: list[Measurement],
) -> None:
    d = p.primary.depth
    for stage, fold in (("primary", p.primary), ("refolded", p.refined)):
        if fold:
            b = fold.depth
            state = {
                ProfileState.UNAVAILABLE: State.MISSING,
                ProfileState.CALIBRATED: State.AVAILABLE,
                ProfileState.UNCALIBRATED: State.UNCERTAIN,
            }.get(b.state, State.CONCERN)
            notes.append(EvidenceNote("profile", state, f"{stage} {b.state.value}"))
            if b.deficit_ppm is not None:
                values.append(
                    Measurement(
                        stage,
                        "center-sampled event mean",
                        b.deficit_ppm,
                        "ppm",
                        "event SEM",
                        b.state.value,
                        b.standard_error_ppm,
                    )
                )
                if fold is p.refined and d.deficit_ppm is not None:
                    _depth(
                        notes,
                        "Refolding",
                        d.deficit_ppm,
                        b.deficit_ppm,
                        max(d.standard_error_ppm or 0, b.standard_error_ppm or 0),
                        policy,
                    )


def _adaptive(
    p: TransitProfile,
    a: AdaptiveProfile | None,
    policy: PriorityPolicy,
    notes: list[EvidenceNote],
    values: list[Measurement],
) -> None:
    d = p.primary.depth
    if a and a.depth_ppm is not None:
        mean = a.settings.aggregation == EventWeighting.MEAN
        label = f"{a.settings.exposure.value} {a.settings.aggregation.value}"
        methods = sorted(
            {i.method for i in a.intervals if mean or i.method != "student"}
        )
        values.append(
            Measurement(
                "adaptive",
                label,
                a.depth_ppm,
                "ppm",
                ", ".join(methods) or "unavailable",
                a.state.value,
                a.sem_ppm if mean else None,
            )
        )
        if a.state in (ProfileState.UNSTABLE, ProfileState.AMBIGUOUS):
            notes.append(EvidenceNote("profile", State.CONCERN, a.state.value))
        if a.settings.exposure != ExposureMode.CENTER or not mean:
            notes.append(
                EvidenceNote(
                    "depth",
                    State.INCOMPARABLE,
                    "Different exposure weighting or aggregation",
                )
            )
        elif d.deficit_ppm is not None:
            _depth(
                notes,
                "Adaptive center mean",
                d.deficit_ppm,
                a.depth_ppm,
                max(d.standard_error_ppm or 0, a.sem_ppm or 0),
                policy,
            )
        if a.refined_depth_ppm is not None:
            _depth(
                notes,
                "Adaptive refolding",
                a.depth_ppm,
                a.refined_depth_ppm,
                a.sem_ppm or 0 if mean else 0,
                policy,
            )
    else:
        notes.append(EvidenceNote("adaptive", State.MISSING, "No adaptive depth"))


def _assess(e: CandidateEvidence, policy: PriorityPolicy) -> CandidateAssessment:
    g = e.group
    peak = g.members[0].peak
    x = peak.candidate
    notes: list[EvidenceNote] = []
    values = [
        Measurement(
            "blind",
            "box depth",
            1e6 * x.fractional_depth,
            "ppm",
            "formal box error",
            "uncalibrated",
            1e6 * peak.depth_error,
        )
    ]
    if g.harmonic_of_primary or peak.harmonic_of_primary:
        notes.append(
            EvidenceNote("orbit", State.CONCERN, "Competing harmonic of primary")
        )
    r = e.refinement
    if r:
        q = r.quality
        state = {
            Reliability.RELIABLE: State.AVAILABLE,
            Reliability.UNSTABLE: State.CONCERN,
            Reliability.UNSUPPORTED: State.MISSING,
        }.get(q.reliability, State.UNCERTAIN)
        notes.append(
            EvidenceNote(
                "refinement", state, ", ".join((q.reliability.value, *q.reasons))
            )
        )
        box = r.primary.final
        if box:
            y = box.candidate
            error = (
                q.uncertainty.combined_ppm if q.uncertainty else box.depth_error * 1e6
            )
            values.append(
                Measurement(
                    "refinement",
                    "box depth",
                    y.fractional_depth * 1e6,
                    "ppm",
                    "combined" if q.uncertainty else "formal box error",
                    "uncalibrated",
                    error,
                )
            )
            _orbit(
                notes,
                "Refinement",
                x.period_days,
                x.epoch_bjd_tdb,
                peak.duration_hours,
                (y.period_days, y.epoch_bjd_tdb, box.duration_hours),
                policy,
            )
            _depth(
                notes,
                "Box depth",
                x.fractional_depth * 1e6,
                y.fractional_depth * 1e6,
                max(error, peak.depth_error * 1e6),
                policy,
            )
    else:
        notes.append(EvidenceNote("refinement", State.MISSING, "No refinement"))
    v = e.vetted
    cycles = set()
    if v:
        cycles = {event.cycle for event in v.diagnostics.events}
        for finding in v.diagnostics.evidence:
            state = {
                Finding.MEASURED: State.AVAILABLE,
                Finding.REVIEW: State.CONCERN,
                Finding.INCONCLUSIVE: State.UNCERTAIN,
            }[finding.state]
            notes.append(
                EvidenceNote("vetting", state, f"{finding.name} {finding.detail}")
            )
    else:
        notes.append(EvidenceNote("vetting", State.MISSING, "No vetting"))
    _profiles(e, policy, notes, values)
    signal = g.score
    supported = min(peak.event_count, len(cycles)) >= policy.minimum_events
    notes.append(
        EvidenceNote(
            "support",
            State.AVAILABLE if supported else State.MISSING,
            f"{peak.event_count} blind events, {len(cycles)} vetted cycles, {g.members[0].reliability.value} noise reliability",
        )
    )
    if (
        signal is None
        or not isfinite(signal)
        or signal <= 0
        or not supported
        or not v
        or not any(f.state != Finding.INCONCLUSIVE for f in v.diagnostics.evidence)
        or v.source.quality.reliability
        in (Reliability.UNSUPPORTED, Reliability.INDETERMINATE)
    ):
        notes.append(
            EvidenceNote(
                "support",
                State.MISSING,
                "Insufficient score, event support or usable diagnostics",
            )
        )
        return CandidateAssessment(
            e, tuple(values), tuple(notes), ReviewQueue.ABSTAIN, (), None
        )
    depth = e.profile.primary.depth.deficit_ppm if e.profile else None
    positive = depth is not None and isfinite(depth) and depth > 0
    if depth is not None and not positive:
        notes.append(
            EvidenceNote(
                "profile",
                State.CONFLICT,
                "Primary fold lacks a finite positive deficit",
            )
        )
    # All downstream stages reuse the blind samples. Apply a single shared discount.
    concern = any(n.state in (State.CONCERN, State.CONFLICT) for n in notes)
    terms = [("blind score", min(signal, policy.signal_cap))]
    if concern:
        terms.append(("shared diagnostic concerns", -policy.concern_penalty))
    score = sum(value for _, value in terms)
    if score < policy.minimum_score:
        notes.append(
            EvidenceNote("signal", State.UNCERTAIN, "Below follow-up threshold")
        )
    eligible = (
        not concern
        and score >= policy.minimum_score
        and v.source.quality.reliability == Reliability.RELIABLE
        and e.profile is not None
        and positive
        and e.profile.source.prediction is not None
    )
    notes.append(
        EvidenceNote(
            "priority",
            State.AVAILABLE if eligible else State.UNCERTAIN,
            "Supported signal for human follow-up"
            if eligible
            else "Inspect limitations before follow-up",
        )
    )
    return CandidateAssessment(
        e,
        tuple(values),
        tuple(notes),
        ReviewQueue.FOLLOW_UP if eligible else ReviewQueue.REVIEW,
        tuple(terms),
        score,
    )


def prioritize_candidates(
    source: PrioritySource,
    policy: PriorityPolicy = _DEFAULT,
    *,
    adaptive: tuple[AdaptiveProfile | None, ...] | None = None,
) -> CandidatePriorities:
    """Return every search group. Stable ties retain blind rank, abstentions last."""
    rows = (_assess(e, policy) for e in _join(source, adaptive))
    return CandidatePriorities(
        source,
        policy,
        tuple(sorted(rows, key=lambda r: (r.score is None, -(r.score or 0)))),
    )
