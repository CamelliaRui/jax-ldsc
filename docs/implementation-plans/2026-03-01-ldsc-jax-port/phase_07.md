# Phase 07: CLI and Integration

**Goal:** Command-line interface and end-to-end workflows

## Scope Boundaries
- In scope:
  - Typer CLI with `munge`, `ldscore`, `h2`, `rg` subcommands
  - End-to-end integration tests
  - Error handling with clear messages
  - Help text for all commands
- Out of scope:
  - Type annotations cleanup (Phase 8)
  - Documentation (Phase 8)

## Dependencies
- Prior phases:
  - Phase 3 (regression)
  - Phase 4 (LD scores)
  - Phase 5 (ingress/munging)
  - Phase 6 (simulation - for integration tests)

## Review Profile
- Profile: `api-cli`
- Why this profile: CLI interface being implemented

## Architecture Profile
- Profile: `compact-workflow`
- Why this profile: Single CLI workflow, unified structure

## Tasks

<!-- START_TASK_1 -->
### Task 7.1: Implement munge Subcommand
- Inputs:
  - `ldsc_jax/munge/munge.py::munge_sumstats`
  - Reference CLI: `munge_sumstats.py --sumstats --out`
- Deliverables:
  - `ldsc_jax/cli/main.py::munge` subcommand
  - Arguments: `--sumstats`, `--out`, `--merge-alleles`, `--n`, `--snp`, etc.
  - Outputs `.sumstats.gz` file
- Files expected to change:
  - `ldsc_jax/cli/main.py`
  - `tests/test_cli_integration.py`
- TDD requirement:
  - failing test: `test_munge_subcommand` fails (subcommand not implemented)
  - minimal implementation: wire munge_sumstats to CLI
  - passing test: CLI produces valid output file
- Verification commands:
  - `ldsc-jax munge --help`
  - `pytest tests/test_cli_integration.py::test_munge_subcommand -v`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 7.2: Implement ldscore Subcommand
- Inputs:
  - `ldsc_jax/core/ldscore.py::compute_ld_scores`
  - `ldsc_jax/ingress/plink.py::read_plink`
  - Reference CLI: `ldsc.py --bfile --l2 --out`
- Deliverables:
  - `ldsc_jax/cli/main.py::ldscore` subcommand
  - Arguments: `--bfile`, `--out`, `--ld-wind-kb`, `--annot`, etc.
  - Outputs `.l2.ldscore.gz` file
- Files expected to change:
  - `ldsc_jax/cli/main.py`
  - `tests/test_cli_integration.py`
- TDD requirement:
  - failing test: `test_ldscore_subcommand` fails (subcommand not implemented)
  - minimal implementation: wire compute_ld_scores to CLI
  - passing test: CLI computes LD scores correctly
- Verification commands:
  - `ldsc-jax ldscore --help`
  - `pytest tests/test_cli_integration.py::test_ldscore_subcommand -v`
<!-- END_TASK_2 -->

<!-- START_TASK_3 -->
### Task 7.3: Implement h2 Subcommand
- Inputs:
  - `ldsc_jax/core/regression.py::estimate_h2`
  - `ldsc_jax/ingress/sumstats.py::read_sumstats`
  - Reference CLI: `ldsc.py --h2 --ref-ld --w-ld --out`
- Deliverables:
  - `ldsc_jax/cli/main.py::h2` subcommand
  - Arguments: `--h2`, `--ref-ld`, `--w-ld`, `--out`, `--intercept`, etc.
  - Outputs h² estimate, SE, intercept to stdout/file
- Files expected to change:
  - `ldsc_jax/cli/main.py`
  - `tests/test_cli_integration.py`
- TDD requirement:
  - failing test: `test_h2_subcommand` fails (subcommand not implemented)
  - minimal implementation: wire estimate_h2 to CLI
  - passing test: CLI produces correct h² output
- Verification commands:
  - `ldsc-jax h2 --help`
  - `pytest tests/test_cli_integration.py::test_h2_subcommand -v`
<!-- END_TASK_3 -->

<!-- START_TASK_4 -->
### Task 7.4: Implement rg Subcommand
- Inputs:
  - `ldsc_jax/core/regression.py::estimate_rg`
  - Reference CLI: `ldsc.py --rg --ref-ld --w-ld --out`
- Deliverables:
  - `ldsc_jax/cli/main.py::rg` subcommand
  - Arguments: `--rg` (comma-separated traits), `--ref-ld`, `--w-ld`, `--out`
  - Outputs rg, SE, z, p to stdout/file
- Files expected to change:
  - `ldsc_jax/cli/main.py`
  - `tests/test_cli_integration.py`
- TDD requirement:
  - failing test: `test_rg_subcommand` fails (subcommand not implemented)
  - minimal implementation: wire estimate_rg to CLI
  - passing test: CLI produces correct rg output
- Verification commands:
  - `ldsc-jax rg --help`
  - `pytest tests/test_cli_integration.py::test_rg_subcommand -v`
<!-- END_TASK_4 -->

<!-- START_TASK_5 -->
### Task 7.5: Implement Error Handling
- Inputs:
  - Reference error messages from `bulik/ldsc`
  - Common failure modes (missing files, invalid formats)
- Deliverables:
  - Clear error messages for invalid input files
  - Help text shown for missing required arguments
  - No raw stack traces for user errors
- Files expected to change:
  - `ldsc_jax/cli/main.py`
  - `tests/test_cli_integration.py`
- TDD requirement:
  - failing test: `test_invalid_input_error` fails (shows stack trace)
  - minimal implementation: wrap errors with user-friendly messages
  - passing test: clear error message, no stack trace
- Verification commands:
  - `pytest tests/test_cli_integration.py::test_invalid_input_error -v`
  - `pytest tests/test_cli_integration.py::test_missing_args_help -v`
<!-- END_TASK_5 -->

## Phase Verification
```text
ldsc-jax --help -> shows all subcommands
ldsc-jax munge --help -> shows munge arguments
ldsc-jax ldscore --help -> shows ldscore arguments
ldsc-jax h2 --help -> shows h2 arguments
ldsc-jax rg --help -> shows rg arguments
pytest tests/test_cli_integration.py -v -> all pass
```

## Review Gate
1. Always run `scientific-code-reviewer` with this phase scope.
2. Apply reviewers from profile baseline:
   - `api-cli`: add `scientific-cli-api-reviewer`
3. Escalate reviewers when touched surfaces require them:
   - CLI/API change -> `scientific-cli-api-reviewer` (already included)
4. Evaluate boundary findings against `compact-workflow` architecture profile.
5. Resolve blocking findings before phase status is `completed`.

## Completion Checklist
- [ ] All task-level failing tests observed before implementation.
- [ ] All phase verification commands pass.
- [ ] All CLI subcommands have help text.
- [ ] Error handling produces clear messages.
- [ ] Review findings resolved or explicitly accepted as non-blocking risk.
- [ ] AC and test traceability updated in implementation plan README.
