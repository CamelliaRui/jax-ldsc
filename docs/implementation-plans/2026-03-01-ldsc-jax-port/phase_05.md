# Phase 05: Ingress and Munging

**Goal:** Summary statistics preprocessing and file parsing

## Scope Boundaries
- In scope:
  - Parse `.sumstats.gz` files
  - Parse `.l2.ldscore` files
  - Summary statistics munging pipeline
  - Z-score computation, filtering, allele alignment
- Out of scope:
  - Simulation (Phase 6)
  - CLI commands (Phase 7)

## Dependencies
- Prior phases:
  - Phase 1 (types)

## Review Profile
- Profile: `api-cli`
- Why this profile: Data ingress APIs, file format handling

## Architecture Profile
- Profile: `compact-workflow`
- Why this profile: Single CLI workflow, unified structure

## Tasks

<!-- START_TASK_1 -->
### Task 5.1: Implement Sumstats Parsing
- Inputs:
  - Reference: `bulik/ldsc/ldscore/parse.py` sumstats, ldscore functions
  - Sample `.sumstats.gz` files
- Deliverables:
  - `ldsc_jax/ingress/sumstats.py::read_sumstats`
  - Uses Polars to read gzipped TSV, returns DataFrame
  - Validates required columns (SNP, N, Z or BETA/SE, A1, A2)
- Files expected to change:
  - `ldsc_jax/ingress/sumstats.py`
  - `tests/test_sumstats_parity.py`
- TDD requirement:
  - failing test: `test_read_sumstats_parity` fails (function not implemented)
  - minimal implementation: Polars-based sumstats reader
  - passing test: parsed data matches NumPy reference
- Verification commands:
  - `pytest tests/test_sumstats_parity.py::test_read_sumstats_parity -v`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 5.2: Implement LD Score File Parsing
- Inputs:
  - Reference: `bulik/ldsc/ldscore/parse.py` ldscore function
  - Sample `.l2.ldscore.gz` files
- Deliverables:
  - `ldsc_jax/ingress/ldscore.py::read_ldscore`
  - Uses Polars to read gzipped TSV
  - Returns DataFrame with SNP, L2 columns
- Files expected to change:
  - `ldsc_jax/ingress/ldscore.py`
  - `tests/test_ldscore_parse_parity.py`
- TDD requirement:
  - failing test: `test_read_ldscore_parity` fails (function not implemented)
  - minimal implementation: Polars-based ldscore reader
  - passing test: parsed data matches NumPy reference
- Verification commands:
  - `pytest tests/test_ldscore_parse_parity.py::test_read_ldscore_parity -v`
<!-- END_TASK_2 -->

<!-- START_TASK_3 -->
### Task 5.3: Implement Munging Pipeline
- Inputs:
  - Reference: `bulik/ldsc/munge_sumstats.py`
  - Sample raw GWAS files
- Deliverables:
  - `ldsc_jax/munge/munge.py::munge_sumstats`
  - Filters SNPs, computes Z-scores, aligns alleles
  - Outputs `.sumstats.gz` format
- Files expected to change:
  - `ldsc_jax/munge/munge.py`
  - `tests/test_munge_parity.py`
- TDD requirement:
  - failing test: `test_munge_output_parity` fails (function not implemented)
  - minimal implementation: port munging pipeline from NumPy/pandas to Polars
  - passing test: munged output matches reference within tolerance
- Verification commands:
  - `pytest tests/test_munge_parity.py::test_munge_output_parity -v`
<!-- END_TASK_3 -->

## Phase Verification
```text
pytest tests/test_sumstats_parity.py -v -> all pass
pytest tests/test_ldscore_parse_parity.py -v -> all pass
pytest tests/test_munge_parity.py -v -> all pass
python -c "from ldsc_jax.ingress.sumstats import read_sumstats" -> exit 0
python -c "from ldsc_jax.ingress.ldscore import read_ldscore" -> exit 0
python -c "from ldsc_jax.munge import munge_sumstats" -> exit 0
```

## Review Gate
1. Always run `scientific-code-reviewer` with this phase scope.
2. Apply reviewers from profile baseline:
   - `api-cli`: add `scientific-cli-api-reviewer`
3. Escalate reviewers when touched surfaces require them:
   - boundary-contract change -> `scientific-architecture-reviewer` (Polars at ingress)
4. Evaluate boundary findings against `compact-workflow` architecture profile.
5. Resolve blocking findings before phase status is `completed`.

## Completion Checklist
- [ ] All task-level failing tests observed before implementation.
- [ ] All phase verification commands pass.
- [ ] Parity tests verify munged output matches reference.
- [ ] Polars used consistently for all file I/O.
- [ ] Review findings resolved or explicitly accepted as non-blocking risk.
- [ ] AC and test traceability updated in implementation plan README.
