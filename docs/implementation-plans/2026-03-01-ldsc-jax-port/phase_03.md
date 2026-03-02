# Phase 03: Regression Core

**Goal:** Heritability and genetic correlation estimation

## Scope Boundaries
- In scope:
  - Hsq and Gencov weight functions
  - `estimate_h2` function
  - `estimate_rg` function
  - `estimate_gencov` function
  - Parity tests for h² and rg estimates
- Out of scope:
  - LD Score computation (Phase 4)
  - File parsing (Phase 5)

## Dependencies
- Prior phases:
  - Phase 2 (jackknife, IRWLS)

## Review Profile
- Profile: `numerics`
- Why this profile: Core estimation algorithms

## Architecture Profile
- Profile: `compact-workflow`
- Why this profile: Single CLI workflow, unified structure

## Tasks

<!-- START_TASK_1 -->
### Task 3.1: Implement Weight Functions
- Inputs:
  - Reference: `bulik/ldsc/ldscore/regressions.py` weight methods
  - Hsq.weights, Gencov.weights
- Deliverables:
  - `ldsc_jax/core/weights.py::hsq_weights`
  - `ldsc_jax/core/weights.py::gencov_weights`
- Files expected to change:
  - `ldsc_jax/core/weights.py`
  - `tests/test_weights_parity.py`
- TDD requirement:
  - failing test: `test_hsq_weights_parity` fails (function not implemented)
  - minimal implementation: port weight functions from NumPy to JAX
  - passing test: weights match reference within tolerance
- Verification commands:
  - `pytest tests/test_weights_parity.py -v`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 3.2: Implement estimate_h2
- Inputs:
  - Reference: `bulik/ldsc/ldscore/regressions.py::Hsq`
  - Reference: `bulik/ldsc/ldscore/sumstats.py::estimate_h2`
  - NumPy reference output (h², SE, intercept) for test data
- Deliverables:
  - `ldsc_jax/core/regression.py::estimate_h2`
  - Returns `HsqResult` with h², SE, intercept, coefficients, delete values
- Files expected to change:
  - `ldsc_jax/core/regression.py`
  - `tests/test_regression_parity.py`
- TDD requirement:
  - failing test: `test_estimate_h2_parity` fails (function not implemented)
  - minimal implementation: port Hsq estimation from NumPy to JAX
  - passing test: h², SE, intercept match reference within tolerance
- Verification commands:
  - `pytest tests/test_regression_parity.py::test_estimate_h2_parity -v`
<!-- END_TASK_2 -->

<!-- START_TASK_3 -->
### Task 3.3: Implement estimate_rg
- Inputs:
  - Reference: `bulik/ldsc/ldscore/regressions.py::Gencov, RG`
  - Reference: `bulik/ldsc/ldscore/sumstats.py::estimate_rg`
  - NumPy reference output (rg, SE, z, p) for test data
- Deliverables:
  - `ldsc_jax/core/regression.py::estimate_gencov`
  - `ldsc_jax/core/regression.py::estimate_rg`
  - Returns `RGResult` with rg, SE, z-score, p-value, nested HsqResults
- Files expected to change:
  - `ldsc_jax/core/regression.py`
  - `tests/test_regression_parity.py`
- TDD requirement:
  - failing test: `test_estimate_rg_parity` fails (function not implemented)
  - minimal implementation: port Gencov and RG estimation from NumPy to JAX
  - passing test: rg, SE, z, p match reference within tolerance
- Verification commands:
  - `pytest tests/test_regression_parity.py::test_estimate_rg_parity -v`
<!-- END_TASK_3 -->

## Phase Verification
```text
pytest tests/test_weights_parity.py -v -> all pass
pytest tests/test_regression_parity.py -v -> all pass
python -c "from ldsc_jax.core.regression import estimate_h2, estimate_rg, estimate_gencov" -> exit 0
python -c "from ldsc_jax.core.weights import hsq_weights, gencov_weights" -> exit 0
```

## Review Gate
1. Always run `scientific-code-reviewer` with this phase scope.
2. Apply reviewers from profile baseline:
   - `numerics`: add `numerics-interface-auditor`
3. Escalate reviewers when touched surfaces require them:
   - numerics change -> `numerics-interface-auditor` (already included)
4. Evaluate boundary findings against `compact-workflow` architecture profile.
5. Resolve blocking findings before phase status is `completed`.

## Completion Checklist
- [ ] All task-level failing tests observed before implementation.
- [ ] All phase verification commands pass.
- [ ] Parity tests verify `rtol=1e-5, atol=1e-8` tolerance.
- [ ] h² and rg estimates match NumPy reference exactly.
- [ ] Review findings resolved or explicitly accepted as non-blocking risk.
- [ ] AC and test traceability updated in implementation plan README.
