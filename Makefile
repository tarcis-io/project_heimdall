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
