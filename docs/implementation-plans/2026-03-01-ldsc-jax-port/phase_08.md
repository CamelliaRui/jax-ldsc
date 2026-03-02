# Phase 08: Polish

**Goal:** Documentation, type annotations, and performance verification

## Scope Boundaries
- In scope:
  - Type annotations (mypy clean)
  - Docstrings for public API
  - Performance comparison vs NumPy reference
  - Architecture compliance verification
- Out of scope:
  - New functionality
  - Bug fixes (unless discovered during review)

## Dependencies
- Prior phases:
  - Phase 7 (all functionality complete)

## Review Profile
- Profile: `full`
- Why this profile: Final review of complete implementation

## Architecture Profile
- Profile: `compact-workflow`
- Why this profile: Single CLI workflow, unified structure

## Tasks

<!-- START_TASK_1 -->
### Task 8.1: Architecture Compliance Verification
- Inputs:
  - Design plan architecture requirements
  - FCIS pattern specification
- Deliverables:
  - Verification that all `core/` modules are pure JAX (no I/O)
  - Verification that all file I/O is in `ingress/` and `cli/`
  - Verification that Polars → JAX conversion happens at boundary
  - Test suite for architecture compliance
- Files expected to change:
  - `tests/test_architecture.py`
- TDD requirement:
  - failing test: `test_core_modules_pure_jax` fails (imports I/O in core)
  - minimal implementation: remove any I/O from core modules
  - passing test: architecture tests pass
- Verification commands:
  - `pytest tests/test_architecture.py -v`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 8.2: Type Annotations
- Inputs:
  - All source files in `ldsc_jax/`
  - mypy strict mode configuration
- Deliverables:
  - Type annotations for all public functions
  - mypy passes with no errors
  - `py.typed` marker (already present from Phase 1)
- Files expected to change:
  - All `ldsc_jax/**/*.py` files
  - `pyproject.toml` (mypy configuration)
- TDD requirement:
  - failing test: `mypy ldsc_jax/` fails with errors
  - minimal implementation: add type annotations
  - passing test: `mypy ldsc_jax/` exits 0
- Verification commands:
  - `mypy ldsc_jax/ --strict`
<!-- END_TASK_2 -->

<!-- START_TASK_3 -->
### Task 8.3: Documentation
- Inputs:
  - All public API functions
  - Design plan API contracts
- Deliverables:
  - Docstrings for all public functions in `core/` and `ingress/`
  - Docstrings for CLI commands
  - Module-level docstrings
- Files expected to change:
  - All `ldsc_jax/**/*.py` files
- TDD requirement:
  - failing test: `pydocstyle ldsc_jax/` fails
  - minimal implementation: add docstrings
  - passing test: `pydocstyle ldsc_jax/` exits 0 (or manual review)
- Verification commands:
  - `python -c "from ldsc_jax.core.regression import estimate_h2; print(estimate_h2.__doc__)"`
<!-- END_TASK_3 -->

<!-- START_TASK_4 -->
### Task 8.4: Performance Verification
- Inputs:
  - NumPy reference implementation
  - Benchmark data (medium-sized GWAS)
- Deliverables:
  - Performance comparison (JAX vs NumPy)
  - Document any performance regressions
  - JIT compilation verification
- Files expected to change:
  - `tests/benchmarks/` (new directory)
- TDD requirement:
  - failing test: N/A (benchmark, not pass/fail)
  - minimal implementation: run benchmarks, document results
  - passing test: no severe performance regressions (>10x slower)
- Verification commands:
  - `pytest tests/benchmarks/ -v --benchmark`
<!-- END_TASK_4 -->

## Phase Verification
```text
mypy ldsc_jax/ --strict -> exit 0
pytest tests/test_architecture.py -v -> all pass
pytest tests/ -v -> all pass (full test suite)
python -c "from ldsc_jax.core.regression import estimate_h2; assert estimate_h2.__doc__" -> exit 0
```

## Review Gate
1. Always run `scientific-code-reviewer` with this phase scope.
2. Apply reviewers from profile baseline:
   - `full`: run all specialized reviewers
   - `scientific-architecture-reviewer`
   - `numerics-interface-auditor`
   - `scientific-cli-api-reviewer`
   - `scientific-inference-algorithm-reviewer`
3. Evaluate boundary findings against `compact-workflow` architecture profile.
4. Resolve blocking findings before phase status is `completed`.

## Completion Checklist
- [ ] All task-level failing tests observed before implementation.
- [ ] All phase verification commands pass.
- [ ] mypy passes with no errors.
- [ ] All public APIs have docstrings.
- [ ] Architecture compliance verified.
- [ ] Performance benchmarks documented.
- [ ] Review findings resolved or explicitly accepted as non-blocking risk.
- [ ] AC and test traceability updated in implementation plan README.
- [ ] All acceptance criteria verified as complete.
