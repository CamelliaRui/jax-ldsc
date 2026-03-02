# Phase 02: Jackknife and IRWLS

**Goal:** Block jackknife and iteratively reweighted least squares

## Scope Boundaries
- In scope:
  - `block_jackknife` function with delete-block values
  - `ratio_jackknife` function for ratio SEs
  - `irwls` function with weight updates
  - Parity tests against NumPy reference
- Out of scope:
  - Regression estimation (Phase 3)
  - Weight functions (Phase 3)

## Dependencies
- Prior phases:
  - Phase 1 (types, stats)

## Review Profile
- Profile: `numerics`
- Why this profile: Core numerical algorithms being ported

## Architecture Profile
- Profile: `compact-workflow`
- Why this profile: Single CLI workflow, unified structure

## Tasks

<!-- START_TASK_1 -->
### Task 2.1: Implement block_jackknife
- Inputs:
  - Reference: `bulik/ldsc/ldscore/jackknife.py` lines 1-150
  - NumPy reference output for test data
- Deliverables:
  - `ldsc_jax/core/jackknife.py::block_jackknife`
  - Returns `JackknifeResult` with `est`, `se`, `delete_values`
- Files expected to change:
  - `ldsc_jax/core/jackknife.py`
  - `tests/test_jackknife_parity.py`
- TDD requirement:
  - failing test: `test_block_jackknife_parity` fails (function not implemented)
  - minimal implementation: port `block_jackknife` from NumPy to JAX
  - passing test: output matches reference within `rtol=1e-5, atol=1e-8`
- Verification commands:
  - `pytest tests/test_jackknife_parity.py::test_block_jackknife_parity -v`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 2.2: Implement ratio_jackknife
- Inputs:
  - Reference: `bulik/ldsc/ldscore/jackknife.py` lines 150-250
  - NumPy reference output for test data
- Deliverables:
  - `ldsc_jax/core/jackknife.py::ratio_jackknife`
  - Computes SE for ratio of two jackknife estimates
- Files expected to change:
  - `ldsc_jax/core/jackknife.py`
  - `tests/test_jackknife_parity.py`
- TDD requirement:
  - failing test: `test_ratio_jackknife_parity` fails (function not implemented)
  - minimal implementation: port `ratio_jackknife` from NumPy to JAX
  - passing test: output matches reference within tolerance
- Verification commands:
  - `pytest tests/test_jackknife_parity.py::test_ratio_jackknife_parity -v`
<!-- END_TASK_2 -->

<!-- START_TASK_3 -->
### Task 2.3: Implement IRWLS
- Inputs:
  - Reference: `bulik/ldsc/ldscore/irwls.py`
  - NumPy reference output for test data
- Deliverables:
  - `ldsc_jax/core/irwls.py::irwls`
  - Iteratively reweighted least squares with convergence check
- Files expected to change:
  - `ldsc_jax/core/irwls.py`
  - `tests/test_irwls_parity.py`
- TDD requirement:
  - failing test: `test_irwls_convergence_parity` fails (function not implemented)
  - minimal implementation: port IRWLS from NumPy to JAX
  - passing test: converged solution matches reference within tolerance
- Verification commands:
  - `pytest tests/test_irwls_parity.py::test_irwls_convergence_parity -v`
<!-- END_TASK_3 -->

## Phase Verification
```text
pytest tests/test_jackknife_parity.py -v -> all pass
pytest tests/test_irwls_parity.py -v -> all pass
python -c "from ldsc_jax.core.jackknife import block_jackknife, ratio_jackknife" -> exit 0
python -c "from ldsc_jax.core.irwls import irwls" -> exit 0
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
- [ ] Review findings resolved or explicitly accepted as non-blocking risk.
- [ ] AC and test traceability updated in implementation plan README.
