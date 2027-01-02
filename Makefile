.DEFAULT_GOAL := check
.PHONY: sync check lint format-check typecheck test format
.PHONY: test-unit test-integration test-regression benchmark benchmark-evaluation

# Environment setup
sync:
	uv sync --locked

# Run the same checks locally and in CI.
check: lint format-check typecheck test

lint:
	uv run --locked ruff check .

format-check:
	uv run --locked ruff format --check .

typecheck:
	uv run --locked mypy

test:
	uv run --locked pytest

# Focused runs omit the full-suite coverage gate.
test-unit test-integration test-regression:
	uv run --locked pytest --no-cov tests/$(@:test-%=%)

# Full products may require network access. Keep evaluation explicit.
benchmark:
	uv run --locked benchmarks/run.py --split development

benchmark-evaluation:
	uv run --locked benchmarks/run.py --split evaluation

# Apply formatting only when requested.
format:
	uv run --locked ruff format .

# Paired blind injections. Use make -s for clean JSON lines on stdout.
.PHONY: recovery recovery-evaluation
recovery:
	uv run --locked python -m benchmarks.recovery --split development

recovery-evaluation:
	uv run --locked python -m benchmarks.recovery --split evaluation

# Controlled sweeps keep previously unseen targets separate.
.PHONY: sensitivity sensitivity-validation profile-detrending
sensitivity:
	uv run --locked python -m benchmarks.sensitivity

sensitivity-validation:
	uv run --locked python -m benchmarks.sensitivity --split validation --strategies biweight-2.0 linear quadratic

profile-detrending:
	uv run --locked python -m benchmarks.performance --split validation

# Matched noise and recovery trials. Validation is an explicit separate run.
.PHONY: noise-recovery noise-recovery-validation
noise-recovery:
	uv run --locked python -m benchmarks.noise_aware --split development

noise-recovery-validation:
	uv run --locked python -m benchmarks.noise_aware --split validation

# Full-product single-signal searches and paired controls.
.PHONY: detection detection-validation detection-injections
detection:
	uv run --locked python -m benchmarks.detection

detection-validation:
	uv run --locked python -m benchmarks.detection --split validation

detection-injections:
	uv run --locked python -m benchmarks.injections

.PHONY: detection-archive
detection-archive:
	uv run --locked python -m benchmarks.injections --archive

# Independent Phase 7.1 control and injection seeds. Save stdout as JSONL.
RANKING_WORKERS ?= 1
.PHONY: ranking ranking-archive
ranking:
	uv run --locked python -m benchmarks.ranking --workers $(RANKING_WORKERS) --calibration 120 --controls 60 --injections 120

ranking-archive:
	uv run --locked python -m benchmarks.ranking_archive

# Phase 7.2 controls and injections use independent, deterministic seed ranges.
READINESS_DIR ?= benchmarks/cache/readiness
READINESS_WORKERS ?= 1
PEAK_COUNT ?= 20
RETAINED_GROUPS ?= 15
SELECTED_GROUPS ?= 5
CALIBRATION_COUNT ?= 500
VALIDATION_COUNT ?= 250
INJECTION_COUNT ?= 120
ALPHA ?= 0.01

.PHONY: calibration detection-losses readiness-summary readiness handoff-archive
calibration:
	mkdir -p "$(READINESS_DIR)"
	uv run --locked python -m benchmarks.calibration --workers $(READINESS_WORKERS) --peaks $(PEAK_COUNT) --controls $(CALIBRATION_COUNT) --validation $(VALIDATION_COUNT) > "$(READINESS_DIR)/controls.jsonl"

detection-losses:
	mkdir -p "$(READINESS_DIR)"
	uv run --locked python -m benchmarks.detection_losses --workers $(READINESS_WORKERS) --peaks $(PEAK_COUNT) --retained $(RETAINED_GROUPS) --selected $(SELECTED_GROUPS) --injections $(INJECTION_COUNT) > "$(READINESS_DIR)/injections.jsonl"

readiness-summary:
	uv run --locked python -m benchmarks.readiness "$(READINESS_DIR)/controls.jsonl" "$(READINESS_DIR)/injections.jsonl" "$(READINESS_DIR)" --alpha $(ALPHA)

readiness: calibration detection-losses
	$(MAKE) readiness-summary

handoff-archive:
	uv run --locked python -m benchmarks.handoff

# Phase 8 diagnostic experiments. The archive run traces refinement allocations.
REFINEMENT_WORKERS ?= 1
.PHONY: refinement refinement-archive
refinement:
	uv run --locked python -m benchmarks.refinement --workers $(REFINEMENT_WORKERS)

refinement-archive:
	uv run --locked python -m benchmarks.refinement --archive --profile

# Phase 8.1 deterministic reports omit machine-dependent timings.
RELIABILITY_DIR ?= benchmarks/cache/reliability
.PHONY: reliability
reliability:
	mkdir -p "$(RELIABILITY_DIR)"
	uv run --locked python -m benchmarks.refinement --workers $(REFINEMENT_WORKERS) > "$(RELIABILITY_DIR)/trials.jsonl"
	uv run --locked python -m benchmarks.refinement --archive > "$(RELIABILITY_DIR)/catalog.jsonl"
	uv run --locked python -m benchmarks.reliability "$(RELIABILITY_DIR)/trials.jsonl" "$(RELIABILITY_DIR)/catalog.jsonl" > "$(RELIABILITY_DIR)/report.json"

# Phase 9 diagnostics use only checksum-pinned offline observations.
VETTING_WORKERS ?= 1
VETTING_DIR ?= benchmarks/cache/vetting
.PHONY: vetting depth-intervals phase9
depth-intervals:
	mkdir -p "$(VETTING_DIR)"
	uv run --locked python -m benchmarks.depth_intervals --workers $(VETTING_WORKERS) > "$(VETTING_DIR)/intervals.json"

vetting:
	mkdir -p "$(VETTING_DIR)"
	uv run --locked python -m benchmarks.vetting --workers $(VETTING_WORKERS) > "$(VETTING_DIR)/vetting.json"

phase9: depth-intervals vetting

# Full prior cohorts may require downloading additional pinned MAST products.
.PHONY: vetting-retention
vetting-retention:
	mkdir -p "$(VETTING_DIR)"
	uv run --locked python -m benchmarks.vetting_retention --workers $(VETTING_WORKERS) > "$(VETTING_DIR)/retention.json"

# Phase 9.1 population studies are independent of the fast, offline CI suite.
PHASE91_DIR ?= benchmarks/cache/phase91
PHASE91_WORKERS ?= 1
.PHONY: phase91-population phase91-null phase91-signals phase91-bootstrap phase91-archive phase91-report phase91
phase91-population:
	mkdir -p "$(PHASE91_DIR)"
	uv run --locked python -m benchmarks.vetting_population --workers $(PHASE91_WORKERS) > "$(PHASE91_DIR)/population.jsonl"

phase91-null: phase91-population
	uv run --locked python -m benchmarks.secondary_controls --workers $(PHASE91_WORKERS) --population "$(PHASE91_DIR)/population.jsonl" > "$(PHASE91_DIR)/null.jsonl"

phase91-signals:
	mkdir -p "$(PHASE91_DIR)"
	uv run --locked python -m benchmarks.secondary_controls --workers $(PHASE91_WORKERS) > "$(PHASE91_DIR)/injections.jsonl"

phase91-bootstrap:
	mkdir -p "$(PHASE91_DIR)"
	uv run --locked python -m benchmarks.vetting_bootstrap --workers $(PHASE91_WORKERS) > "$(PHASE91_DIR)/bootstrap.jsonl"

phase91-archive:
	mkdir -p "$(PHASE91_DIR)"
	uv run --locked python -m benchmarks.secondary_archive > "$(PHASE91_DIR)/archive.json"
	$(MAKE) vetting vetting-retention VETTING_DIR="$(PHASE91_DIR)" VETTING_WORKERS=$(PHASE91_WORKERS)

phase91-report:
	uv run --locked python -m benchmarks.secondary_report "$(PHASE91_DIR)"

phase91: phase91-null phase91-signals phase91-bootstrap phase91-archive
	$(MAKE) phase91-report

# Phase 10 uses only local, checksum-verified products and seeded simulations.
PHASE10_DIR ?= benchmarks/cache/phase10
PHASE10_WORKERS ?= 1
.PHONY: phase10-archive phase10-injections phase10
phase10-archive:
	mkdir -p "$(PHASE10_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.physical --workers $(PHASE10_WORKERS) > "$(PHASE10_DIR)/archive.json"

phase10-injections:
	mkdir -p "$(PHASE10_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.physical_injections --workers $(PHASE10_WORKERS) > "$(PHASE10_DIR)/injections.json"

phase10: phase10-archive phase10-injections
	$(MAKE) phase10-report

.PHONY: phase10-report
phase10-report:
	uv run --locked python -m benchmarks.physical_report "$(PHASE10_DIR)"

# Phase 10.1 reliability and calibration. All observations are pinned locally.
PHASE101_DIR ?= benchmarks/cache/phase101
PHASE101_WORKERS ?= 4
.PHONY: phase101 phase101-population phase101-replay phase101-archive phase101-report
phase101-population:
	mkdir -p "$(PHASE101_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.geometry_population --workers $(PHASE101_WORKERS) > "$(PHASE101_DIR)/population.jsonl"

phase101-replay:
	mkdir -p "$(PHASE101_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.geometry_replay --workers $(PHASE101_WORKERS) > "$(PHASE101_DIR)/replay.jsonl"

phase101-archive:
	mkdir -p "$(PHASE101_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.geometry_archive --workers $(PHASE101_WORKERS) > "$(PHASE101_DIR)/archive.json"

phase101-report:
	uv run --locked python -m benchmarks.geometry_report "$(PHASE101_DIR)"

phase101: phase101-population phase101-replay phase101-archive
	$(MAKE) phase101-report

# Phase 11. Keep bounded screens separate from longer validation runs.
PHASE11_DIR ?= benchmarks/cache/phase11
PHASE11_WORKERS ?= 4
.PHONY: phase11 phase11-trials phase11-sbc phase11-archive phase11-report
phase11-trials:
	mkdir -p "$(PHASE11_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.posterior --workers $(PHASE11_WORKERS) > "$(PHASE11_DIR)/trials.jsonl"

phase11-sbc:
	mkdir -p "$(PHASE11_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.posterior_validation --workers $(PHASE11_WORKERS) > "$(PHASE11_DIR)/sbc.jsonl"

phase11-archive:
	mkdir -p "$(PHASE11_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.posterior_validation --archive --workers $(PHASE11_WORKERS) > "$(PHASE11_DIR)/archive.jsonl"

phase11-report:
	uv run --locked python -m benchmarks.posterior_report "$(PHASE11_DIR)"

phase11: phase11-grazing phase11-controls phase11-trials phase11-sbc phase11-archive
	$(MAKE) phase11-report

.PHONY: phase11-controls
phase11-controls:
	mkdir -p "$(PHASE11_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.posterior_controls --workers $(PHASE11_WORKERS) > "$(PHASE11_DIR)/controls.jsonl"

.PHONY: phase11-grazing
phase11-grazing:
	mkdir -p "$(PHASE11_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.posterior_controls --grazing --workers $(PHASE11_WORKERS) > "$(PHASE11_DIR)/grazing.jsonl"

# Phase 11.1. Reproduce offline trials without modifying the pinned results.
PHASE111_DIR ?= benchmarks/cache/phase111
PHASE111_WORKERS ?= 4
.PHONY: phase111 phase111-screen phase111-long phase111-extended phase111-retention phase111-report
phase111-screen phase111-long phase111-extended:
	mkdir -p "$(PHASE111_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.population_validation --workers $(PHASE111_WORKERS) $(if $(filter phase111-screen,$@),,--$(patsubst phase111-%,%,$@)) > "$(PHASE111_DIR)/$(patsubst phase111-%,%,$@).jsonl"

phase111-retention:
	OPENBLAS_NUM_THREADS=1 $(MAKE) vetting-retention VETTING_WORKERS=$(PHASE111_WORKERS) VETTING_DIR="$(PHASE111_DIR)"

phase111-report:
	uv run --locked python -m benchmarks.population_report "$(PHASE111_DIR)"

phase111: phase111-screen phase111-long phase111-extended phase111-retention
	$(MAKE) phase111-report

# Phase 11.2. Keep generated output separate from the frozen baseline.
PHASE112_DIR ?= benchmarks/cache/phase112
PHASE112_WORKERS ?= 4
PHASE112_STAGES := screen boundary long balanced resolved archive injections matched followup
PHASE112_RUNS := $(addprefix phase112-,$(PHASE112_STAGES))
.PHONY: phase112 $(PHASE112_RUNS) phase112-reference phase112-retention phase112-report phase112-full phase112-validation

$(PHASE112_RUNS) phase112-full: phase112-%:
	mkdir -p "$(PHASE112_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.umbrella_validation --stage $* --workers $(PHASE112_WORKERS) > "$(PHASE112_DIR)/$*.jsonl"

phase112-reference:
	mkdir -p "$(PHASE112_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked --group reference python -m benchmarks.umbrella_reference --workers $(PHASE112_WORKERS) > "$(PHASE112_DIR)/reference.jsonl"

phase112-retention:
	OPENBLAS_NUM_THREADS=1 $(MAKE) vetting-retention VETTING_WORKERS=$(PHASE112_WORKERS) VETTING_DIR="$(PHASE112_DIR)"

phase112-report:
	uv run --locked python -m benchmarks.umbrella_report "$(PHASE112_DIR)"

phase112: $(PHASE112_RUNS) phase112-retention phase112-reference
	$(MAKE) phase112-report

# Run after phase112 to expand the long budget to every synthetic case.
phase112-validation: phase112-full
	uv run --locked python -m benchmarks.umbrella_report "$(PHASE112_DIR)" --full

# Phase 11.3. Optional reference backend and replayable strategy comparison.
PHASE113_DIR ?= benchmarks/cache/phase113
PHASE113_WORKERS ?= 4
PHASE113_RUNS := phase113-matched phase113-deep phase113-real phase113-validation
.PHONY: phase113 phase113-fallback $(PHASE113_RUNS) phase113-analytical phase113-nested phase113-retention phase113-report

$(PHASE113_RUNS): phase113-%:
	mkdir -p "$(PHASE113_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.strategy_trials --stage $* --workers $(PHASE113_WORKERS) > "$(PHASE113_DIR)/$*.jsonl"

phase113-analytical:
	mkdir -p "$(PHASE113_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.strategy_analytical > "$(PHASE113_DIR)/analytical.jsonl"

phase113-nested:
	mkdir -p "$(PHASE113_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked --group reference python -m benchmarks.strategy_nested --workers $(PHASE113_WORKERS) > "$(PHASE113_DIR)/nested.jsonl"

phase113-fallback:
	mkdir -p "$(PHASE113_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked --group reference python -m benchmarks.strategy_fallback > "$(PHASE113_DIR)/fallback.jsonl"

phase113-retention:
	OPENBLAS_NUM_THREADS=1 $(MAKE) vetting-retention VETTING_WORKERS=$(PHASE113_WORKERS) VETTING_DIR="$(PHASE113_DIR)"

phase113-report:
	uv run --locked python -m benchmarks.strategy_report "$(PHASE113_DIR)"

phase113: phase113-analytical $(PHASE113_RUNS) phase113-retention phase113-nested phase113-fallback
	$(MAKE) phase113-report

# Phase 12 compares deterministic predictions with and without inference.
.PHONY: phase12
phase12:
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.characterization

# Phase 12.1. Keep the 1,696 paired simulations and archive trials outside CI.
PHASE121_DIR ?= benchmarks/cache/phase121
PHASE121_WORKERS ?= 4
.PHONY: phase121 phase121-report phase121-synthetic phase121-real phase121-chronological

phase121-synthetic phase121-real: phase121-%:
	mkdir -p "$(PHASE121_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.ephemeris_trials --stage $* --workers $(PHASE121_WORKERS) > "$(PHASE121_DIR)/$*.jsonl"

phase121-chronological:
	mkdir -p "$(PHASE121_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.ephemeris_holdout > "$(PHASE121_DIR)/chronological.jsonl"

phase121-report:
	uv run --locked python -m benchmarks.ephemeris_report "$(PHASE121_DIR)"

phase121: phase121-synthetic phase121-real phase121-chronological
	$(MAKE) phase121-report

# Phase 13 event-balanced transit profiles and offline depth recovery.
PHASE13_DIR ?= benchmarks/cache/phase13
PHASE13_WORKERS ?= 4
.PHONY: phase13 phase13-report
phase13:
	mkdir -p "$(PHASE13_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.profile_trials --workers $(PHASE13_WORKERS) > "$(PHASE13_DIR)/trials.jsonl"
	$(MAKE) phase13-report

phase13-report:
	uv run --locked python -m benchmarks.profile_report "$(PHASE13_DIR)"

# Phase 13.1 paired profile recovery and held-out interval calibration.
PHASE131_DIR ?= benchmarks/cache/phase131
PHASE131_WORKERS ?= 4
.PHONY: phase131 phase131-report
phase131:
	mkdir -p "$(PHASE131_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.adaptive_trials --workers $(PHASE131_WORKERS) > "$(PHASE131_DIR)/trials.jsonl"
	$(MAKE) phase131-report

phase131-report:
	uv run --locked python -m benchmarks.adaptive_report "$(PHASE131_DIR)"

# Phase 14 blind candidate prioritization and retention audit.
PHASE14_DIR ?= benchmarks/cache/phase14
PHASE14_WORKERS ?= 4
.PHONY: phase14 phase14-report
phase14:
	mkdir -p "$(PHASE14_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.priority_trials --workers $(PHASE14_WORKERS) > "$(PHASE14_DIR)/trials.jsonl"
	$(MAKE) phase14-report

phase14-report:
	uv run --locked python -m benchmarks.priority_report "$(PHASE14_DIR)"

# Phase 14.1 paired review strategies and independent injection seeds.
PHASE141_DIR ?= benchmarks/cache/phase141
PHASE141_WORKERS ?= 4
.PHONY: phase141 phase141-report
phase141:
	mkdir -p "$(PHASE141_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.review_trials --workers $(PHASE141_WORKERS) > "$(PHASE141_DIR)/trials.jsonl"
	$(MAKE) phase141-report

phase141-report:
	uv run --locked python -m benchmarks.review_report "$(PHASE141_DIR)"

# Phase 14.2 independent eligibility and optional centered timing experiments.
PHASE142_DIR ?= benchmarks/cache/phase142
PHASE142_WORKERS ?= 4
.PHONY: phase142 phase142-report
phase142:
	mkdir -p "$(PHASE142_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.eligibility_trials --workers $(PHASE142_WORKERS) > "$(PHASE142_DIR)/trials.jsonl"
	$(MAKE) phase142-report

phase142-report:
	uv run --locked python -m benchmarks.eligibility_report "$(PHASE142_DIR)"

# Optional post-hoc comparison against the original stars after phase142.
.PHONY: phase142-overlap
phase142-overlap:
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.eligibility_overlap "$(PHASE142_DIR)" --workers $(PHASE142_WORKERS)

# Phase 15 iterative residual search and paired removal experiments.
PHASE15_DIR ?= benchmarks/cache/phase15
PHASE15_WORKERS ?= 4
.PHONY: phase15 phase15-report
phase15:
	mkdir -p "$(PHASE15_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.multisignal_trials --workers $(PHASE15_WORKERS) > "$(PHASE15_DIR)/trials.jsonl"
	$(MAKE) phase15-report

phase15-report:
	uv run --locked python -m benchmarks.multisignal_report "$(PHASE15_DIR)"

# Optional local CPU measurements, independent of the deterministic report.
.PHONY: phase15-cost
phase15-cost:
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.multisignal_cost "$(PHASE15_DIR)"

# Phase 15.1 paired adaptive recovery, fresh stars and bounded beam comparison.
PHASE151_DIR ?= benchmarks/cache/phase151
PHASE151_WORKERS ?= 4
.PHONY: phase151 phase151-report
phase151:
	mkdir -p "$(PHASE151_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.system_trials --workers $(PHASE151_WORKERS) > "$(PHASE151_DIR)/trials.jsonl"
	$(MAKE) phase151-report

phase151-report:
	uv run --locked python -m benchmarks.system_report "$(PHASE151_DIR)"

# Phase 15.2 independent shape scans and paired signal-transfer diagnostics.
PHASE152_DIR ?= benchmarks/cache/phase152
PHASE152_WORKERS ?= 4
.PHONY: phase152 phase152-report
phase152:
	mkdir -p "$(PHASE152_DIR)"
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.discovery_trials --workers $(PHASE152_WORKERS) > "$(PHASE152_DIR)/trials.jsonl"
	$(MAKE) phase152-report

phase152-report:
	uv run --locked python -m benchmarks.discovery_report "$(PHASE152_DIR)"

# Phase 15.3 weak-signal validation and paired depth attribution.
PHASE153_DIR ?= benchmarks/cache/phase153
PHASE153_WORKERS ?= 4
.PHONY: phase153 phase153-report
phase153:
	$(MAKE) phase153-whitening
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.weak_trials "$(PHASE153_DIR)" --workers $(PHASE153_WORKERS)
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.weak_comparison "$(PHASE153_DIR)" --workers $(PHASE153_WORKERS)
	$(MAKE) phase153-report

phase153-report:
	uv run --locked python -m benchmarks.weak_report "$(PHASE153_DIR)"

.PHONY: phase153-whitening
phase153-whitening:
	uv run --locked python -m benchmarks.weak_whitening "$(PHASE153_DIR)"

# Phase 16 complete FITS-to-report validation against the frozen search.
PHASE16_DIR ?= benchmarks/cache/phase16
PHASE16_WORKERS ?= 3
.PHONY: phase16 phase16-report
phase16:
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.science_trials "$(PHASE16_DIR)" --workers $(PHASE16_WORKERS)
	$(MAKE) phase16-report

phase16-report:
	uv run --locked python -m benchmarks.science_report "$(PHASE16_DIR)"

# Phase 16.1 isolated, star-disjoint validation. Larger tiers require fresh data.
PHASE161_TIER ?= offline
PHASE161_DIR ?= benchmarks/cache/phase161-$(PHASE161_TIER)
PHASE161_MANIFEST ?= benchmarks/v16_1/products.json
PHASE161_WORKERS ?= 4
.PHONY: phase161 phase161-resume phase161-extended phase161-full phase161-report
phase161 phase161-resume:
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.study_run "$(PHASE161_DIR)" --workers $(PHASE161_WORKERS) --tier "$(PHASE161_TIER)" --manifest "$(PHASE161_MANIFEST)" $(if $(filter phase161-resume,$@),--resume)
	$(MAKE) phase161-report

phase161-extended phase161-full:
	$(MAKE) phase161 PHASE161_TIER=$(@:phase161-%=%)

phase161-report:
	OPENBLAS_NUM_THREADS=1 uv run --locked python -m benchmarks.study_report "$(PHASE161_DIR)" --manifest "$(PHASE161_MANIFEST)"

# Phase 16.2 separates execution, inference and scoring. Holdout is opt-in.
PHASE162_TIER ?= offline
PHASE162_DIR ?= benchmarks/cache/162-$(PHASE162_TIER)
PHASE162_WORKERS ?= 4
PHASE162_MANIFEST ?=
PHASE162_DATA = $(if $(PHASE162_MANIFEST),--manifest "$(PHASE162_MANIFEST)")
PHASE162_PY = OPENBLAS_NUM_THREADS=1 uv run --locked python -m
.PHONY: phase162 phase162-pilot phase162-extended phase162-full phase162-archive
.PHONY: phase162-trials phase162-bayes phase162-sbc phase162-report phase162-holdout
phase162:
	$(MAKE) phase162-trials
	$(MAKE) phase162-bayes
ifeq ($(PHASE162_TIER),pilot)
	$(MAKE) phase162-sbc
endif
	$(MAKE) phase162-report

phase162-pilot phase162-extended phase162-full:
	$(MAKE) phase162 PHASE162_TIER=$(@:phase162-%=%)

phase162-archive:
	$(PHASE162_PY) benchmarks.certify_inputs "$(PHASE162_REQUESTS)" "$(PHASE162_MANIFEST)"

phase162-trials:
	$(PHASE162_PY) benchmarks.certify_run "$(PHASE162_DIR)" --tier $(PHASE162_TIER) --workers $(PHASE162_WORKERS) $(PHASE162_DATA)

phase162-bayes:
	OPENBLAS_NUM_THREADS=1 uv run --locked --group reference python -m benchmarks.certify_bayes "$(PHASE162_DIR)" --tier $(PHASE162_TIER) --workers $(PHASE162_WORKERS)

phase162-sbc:
	$(PHASE162_PY) benchmarks.certify_sbc "$(PHASE162_DIR)" --workers $(PHASE162_WORKERS)

phase162-report:
	$(PHASE162_PY) benchmarks.certify_report "$(PHASE162_DIR)" $(PHASE162_DATA)

phase162-holdout:
	$(PHASE162_PY) benchmarks.certify_run "$(PHASE162_DIR)" --tier $(PHASE162_TIER) --workers $(PHASE162_WORKERS) $(PHASE162_DATA) --unseal
	$(PHASE162_PY) benchmarks.certify_report "$(PHASE162_DIR)" $(PHASE162_DATA) --unseal
