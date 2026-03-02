# Phase 06: Simulation Validation

**Goal:** Implement and verify simulation pathways that align with inferential assumptions.

## Scope Boundaries
- In scope:
  - `simulate_h2` and `simulate_rg` API implementation
  - Deterministic RNG/seed behavior
  - Parameter recovery validation (h², rg, intercept)
  - h²=0 edge case validation
- Out of scope:
  - Model redesign
  - Non-validation feature work

## Dependencies
- Prior phases:
  - Phase 3 (regression: estimate_h2, estimate_rg)

## Simulation Contract Reference
- Design plan section: `Simulation-based validation` in DoD
- Kickoff contract: `.scientific/kickoff.md` simulation contract
- Expected simulate entrypoints:
  ```python
  def simulate_h2(
      key: PRNGKey,
      n_snps: int,
      n_samples: int,
      h2: float,
      intercept: float = 1.0,
      n_blocks: int = 200,
  ) -> SimulatedH2Data

  def simulate_rg(
      key: PRNGKey,
      n_snps: int,
      n_samples: int,
      h2_1: float,
      h2_2: float,
      rg: float,
      intercept: float = 1.0,
      n_blocks: int = 200,
  ) -> SimulatedRGData
  ```

## Review Profile
- Profile: `inference`
- Why this profile: Simulation-based validation of inference procedures

## Architecture Profile
- Profile: `compact-workflow`
- Why this profile: Single CLI workflow, unified structure

## Tasks

<!-- START_TASK_1 -->
### Task 6.1: Implement simulate_h2 Interface
- Inputs:
  - Reference: `bulik/ldsc/test/simulate.py`
  - Kickoff simulation contract
  - Explicit PRNG key input
- Deliverables:
  - `ldsc_jax/sim/simulate.py::simulate_h2`
  - Generates: chi-squared statistics, LD scores, sample sizes, weights
  - Returns `SimulatedH2Data` NamedTuple
  - Deterministic given same PRNG key
- Files expected to change:
  - `ldsc_jax/sim/simulate.py`
  - `ldsc_jax/sim/types.py`
  - `tests/test_simulation_recovery.py`
- TDD requirement:
  - failing test: `test_simulate_h2_returns_data` fails (function not implemented)
  - minimal implementation: generate synthetic LDSC data
  - passing test: function returns valid SimulatedH2Data
- Verification commands:
  - `pytest tests/test_simulation_recovery.py::test_simulate_h2_returns_data -v`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 6.2: Implement simulate_rg Interface
- Inputs:
  - Reference: `bulik/ldsc/test/simulate.py`
  - Kickoff simulation contract
  - Explicit PRNG key input
- Deliverables:
  - `ldsc_jax/sim/simulate.py::simulate_rg`
  - Generates: paired Z-scores, LD scores, sample sizes for two traits
  - Returns `SimulatedRGData` NamedTuple
  - Deterministic given same PRNG key
- Files expected to change:
  - `ldsc_jax/sim/simulate.py`
  - `ldsc_jax/sim/types.py`
  - `tests/test_simulation_recovery.py`
- TDD requirement:
  - failing test: `test_simulate_rg_returns_data` fails (function not implemented)
  - minimal implementation: generate synthetic paired trait data
  - passing test: function returns valid SimulatedRGData
- Verification commands:
  - `pytest tests/test_simulation_recovery.py::test_simulate_rg_returns_data -v`
<!-- END_TASK_2 -->

<!-- START_TASK_3 -->
### Task 6.3: Parameter Recovery Validation
- Inputs:
  - `simulate_h2` and `simulate_rg` functions
  - `estimate_h2` and `estimate_rg` functions
  - Recovery experiment definitions:
    - h² recovery: true h² in {0.1, 0.3, 0.5, 0.7}, 100 simulations each
    - rg recovery: true rg in {-0.5, 0.0, 0.5}, 100 simulations each
    - Intercept recovery: true intercept in {1.0, 1.1, 1.2}
- Deliverables:
  - `tests/test_simulation_recovery.py::test_h2_recovery`
  - `tests/test_simulation_recovery.py::test_rg_recovery`
  - `tests/test_simulation_recovery.py::test_intercept_recovery`
  - `tests/test_simulation_recovery.py::test_h2_zero_edge_case`
  - Pass threshold: mean estimate within 2 SE of true value
- Files expected to change:
  - `tests/test_simulation_recovery.py`
- TDD requirement:
  - failing test: `test_h2_recovery` fails (estimates don't match true values)
  - minimal implementation: verify simulation + estimation pipeline
  - passing test: recovery within 2 SE for 100 simulations
- Verification commands:
  - `pytest tests/test_simulation_recovery.py::test_h2_recovery -v`
  - `pytest tests/test_simulation_recovery.py::test_rg_recovery -v`
  - `pytest tests/test_simulation_recovery.py::test_intercept_recovery -v`
  - `pytest tests/test_simulation_recovery.py::test_h2_zero_edge_case -v`
<!-- END_TASK_3 -->

<!-- START_TASK_4 -->
### Task 6.4: Reproducibility Verification
- Inputs:
  - `simulate_h2` and `simulate_rg` with explicit PRNG keys
- Deliverables:
  - `tests/test_simulation_recovery.py::test_prng_determinism`
  - Same key produces identical output
  - Different keys produce different output
- Files expected to change:
  - `tests/test_simulation_recovery.py`
- TDD requirement:
  - failing test: `test_prng_determinism` fails (non-deterministic output)
  - minimal implementation: ensure explicit PRNG threading
  - passing test: deterministic replay verified
- Verification commands:
  - `pytest tests/test_simulation_recovery.py::test_prng_determinism -v`
<!-- END_TASK_4 -->

## Phase Verification
```text
pytest tests/test_simulation_recovery.py -v -> all pass
python -c "from ldsc_jax.sim import simulate_h2, simulate_rg" -> exit 0
# Recovery verification (longer running):
pytest tests/test_simulation_recovery.py::test_h2_recovery -v -> pass
pytest tests/test_simulation_recovery.py::test_rg_recovery -v -> pass
```

## Review Gate
1. Run `scientific-code-reviewer` with simulation-validation scope.
2. Apply profile baseline:
   - `inference`: add `numerics-interface-auditor` and `scientific-inference-algorithm-reviewer`
3. Escalate reviewers when touched surfaces require them:
   - boundary-contract change -> `scientific-architecture-reviewer`
4. Run `scientific-test-analyst` checks for simulation traceability coverage.
5. Evaluate boundary findings against `compact-workflow` architecture profile.
6. Resolve blocking findings before phase status is `completed`.

## Completion Checklist
- [ ] `simulate_h2` and `simulate_rg` contracts implemented.
- [ ] Deterministic seed behavior verified.
- [ ] h² recovery test passes (100 simulations, within 2 SE).
- [ ] rg recovery test passes (100 simulations, within 2 SE).
- [ ] Intercept recovery test passes.
- [ ] h²=0 edge case passes (CI includes 0).
- [ ] Phase verification commands pass.
- [ ] Review findings resolved or explicitly accepted as non-blocking risk.
- [ ] Simulation traceability updated in implementation plan `README.md` and `test-requirements.md`.
