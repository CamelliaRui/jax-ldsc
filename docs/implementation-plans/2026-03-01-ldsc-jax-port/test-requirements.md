# Test Requirements

Use this file to enforce acceptance-criteria-to-test traceability.

## Requirements Matrix
| Test ID | AC ID | Phase | Task IDs | Test Type | Command | Failure-First Evidence Required | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TEST-001 | ldsc-jax-port.AC1.1 | 1 | 1.1, 1.2 | integration | `pip install -e . && python -c "import ldsc_jax"` | yes | pending |
| TEST-002 | ldsc-jax-port.AC1.2 | 1 | 1.2 | unit | `pytest tests/test_imports.py::test_submodule_imports` | yes | pending |
| TEST-003 | ldsc-jax-port.AC1.3 | 1 | 1.2 | unit | `pytest tests/test_imports.py::test_py_typed_marker` | yes | pending |
| TEST-004 | ldsc-jax-port.AC1.4 | 1 | 1.2 | unit | `pytest tests/test_imports.py::test_graceful_jax_error` | yes | pending |
| TEST-005 | ldsc-jax-port.AC2.1 | 2 | 2.1 | numerics-regression | `pytest tests/test_jackknife_parity.py::test_block_jackknife_parity` | yes | pending |
| TEST-006 | ldsc-jax-port.AC2.2 | 2 | 2.2 | numerics-regression | `pytest tests/test_jackknife_parity.py::test_ratio_jackknife_parity` | yes | pending |
| TEST-007 | ldsc-jax-port.AC2.3 | 2 | 2.3 | numerics-regression | `pytest tests/test_irwls_parity.py::test_irwls_convergence_parity` | yes | pending |
| TEST-008 | ldsc-jax-port.AC2.4 | 3 | 3.2 | numerics-regression | `pytest tests/test_regression_parity.py::test_estimate_h2_parity` | yes | pending |
| TEST-009 | ldsc-jax-port.AC2.5 | 3 | 3.3 | numerics-regression | `pytest tests/test_regression_parity.py::test_estimate_rg_parity` | yes | pending |
| TEST-010 | ldsc-jax-port.AC2.6 | 4 | 4.2 | numerics-regression | `pytest tests/test_ldscore_parity.py::test_compute_ld_scores_parity` | yes | pending |
| TEST-011 | ldsc-jax-port.AC2.7 | 5 | 5.3 | numerics-regression | `pytest tests/test_munge_parity.py::test_munge_output_parity` | yes | pending |
| TEST-012 | ldsc-jax-port.AC2.8 | 2 | 2.1 | unit | `pytest tests/test_jackknife_parity.py::test_parity_failure_message` | yes | pending |
| TEST-013 | ldsc-jax-port.AC3.1 | 6 | 6.1, 6.3 | simulation-calibration | `pytest tests/test_simulation_recovery.py::test_h2_recovery` | yes | pending |
| TEST-014 | ldsc-jax-port.AC3.2 | 6 | 6.2, 6.3 | simulation-calibration | `pytest tests/test_simulation_recovery.py::test_rg_recovery` | yes | pending |
| TEST-015 | ldsc-jax-port.AC3.3 | 6 | 6.3 | simulation-calibration | `pytest tests/test_simulation_recovery.py::test_intercept_recovery` | yes | pending |
| TEST-016 | ldsc-jax-port.AC3.4 | 6 | 6.1, 6.2 | unit | `pytest tests/test_simulation_recovery.py::test_prng_determinism` | yes | pending |
| TEST-017 | ldsc-jax-port.AC3.5 | 6 | 6.3 | simulation-calibration | `pytest tests/test_simulation_recovery.py::test_h2_zero_edge_case` | yes | pending |
| TEST-018 | ldsc-jax-port.AC4.1 | 7 | 7.1 | cli-contract | `pytest tests/test_cli_integration.py::test_munge_subcommand` | yes | pending |
| TEST-019 | ldsc-jax-port.AC4.2 | 7 | 7.2 | cli-contract | `pytest tests/test_cli_integration.py::test_ldscore_subcommand` | yes | pending |
| TEST-020 | ldsc-jax-port.AC4.3 | 7 | 7.3 | cli-contract | `pytest tests/test_cli_integration.py::test_h2_subcommand` | yes | pending |
| TEST-021 | ldsc-jax-port.AC4.4 | 7 | 7.4 | cli-contract | `pytest tests/test_cli_integration.py::test_rg_subcommand` | yes | pending |
| TEST-022 | ldsc-jax-port.AC4.5 | 7 | 7.5 | cli-contract | `pytest tests/test_cli_integration.py::test_invalid_input_error` | yes | pending |
| TEST-023 | ldsc-jax-port.AC4.6 | 7 | 7.5 | cli-contract | `pytest tests/test_cli_integration.py::test_missing_args_help` | yes | pending |
| TEST-024 | ldsc-jax-port.AC5.1 | 8 | 8.1 | integration | `pytest tests/test_architecture.py::test_core_modules_pure_jax` | yes | pending |
| TEST-025 | ldsc-jax-port.AC5.2 | 8 | 8.1 | integration | `pytest tests/test_architecture.py::test_io_confined_to_shell` | yes | pending |
| TEST-026 | ldsc-jax-port.AC5.3 | 8 | 8.1 | integration | `pytest tests/test_architecture.py::test_polars_to_jax_boundary` | yes | pending |
| TEST-027 | ldsc-jax-port.AC5.4 | 1 | 1.2 | unit | `pytest tests/test_imports.py::test_x64_enabled` | yes | pending |

## Test Types
- `unit`: single function/module behavior
- `integration`: boundary crossing and API composition
- `property`: invariants and edge behavior
- `cli-contract`: stdout/stderr/exit-code and parse behavior
- `numerics-regression`: solver result/stability/transform behavior
- `simulation-calibration`: parameter recovery, SBC, or posterior predictive simulation checks

## Hard Requirements
1. Every AC must have at least one mapped test.
2. Every behavior-changing task must have failure-first evidence.
3. Every bug fix must include a regression test.
4. Phase completion is blocked when mapped tests are missing or failing.

## Parity Test Configuration
All numerics-regression tests use the following tolerances:
- `rtol=1e-5` (relative tolerance)
- `atol=1e-8` (absolute tolerance)

Reference implementation: `bulik/ldsc` commit `2fdeeb3b44379408794154993dbd6101b8946b7e`

## Simulation Calibration Tests
Recovery tests run 100 simulations and verify:
- Mean estimate within 2 SE of true parameter value
- Coverage: ~95% of estimates within 2 SE
