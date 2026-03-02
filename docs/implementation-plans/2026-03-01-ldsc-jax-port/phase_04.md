# Phase 04: LD Score Computation

**Goal:** Compute LD scores from genotype data

## Scope Boundaries
- In scope:
  - BED/BIM/FAM parsing (Plink format)
  - Genotype normalization
  - `compute_ld_scores` function with block-based correlation
  - Parity tests for LD score computation
- Out of scope:
  - Summary statistics parsing (Phase 5)
  - Munging (Phase 5)

## Dependencies
- Prior phases:
  - Phase 1 (types)

## Review Profile
- Profile: `numerics`
- Why this profile: Core LD score algorithm with genotype processing

## Architecture Profile
- Profile: `compact-workflow`
- Why this profile: Single CLI workflow, unified structure

## Tasks

<!-- START_TASK_1 -->
### Task 4.1: Implement Plink BED/BIM/FAM Parsing
- Inputs:
  - Reference: `bulik/ldsc/ldscore/ldscore.py` PlinkBEDFile class
  - BED format specification (2-bit encoding)
- Deliverables:
  - `ldsc_jax/ingress/plink.py::read_plink`
  - Parses BED/BIM/FAM files, returns normalized genotype array
  - Uses Polars for metadata (BIM/FAM), binary read for BED
- Files expected to change:
  - `ldsc_jax/ingress/plink.py`
  - `ldsc_jax/ingress/types.py`
  - `tests/test_plink_parity.py`
- TDD requirement:
  - failing test: `test_read_plink_parity` fails (function not implemented)
  - minimal implementation: parse BED file, normalize genotypes
  - passing test: normalized genotypes match NumPy reference
- Verification commands:
  - `pytest tests/test_plink_parity.py::test_read_plink_parity -v`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 4.2: Implement compute_ld_scores
- Inputs:
  - Reference: `bulik/ldsc/ldscore/ldscore.py` getBlockLefts, nextSNP, ldScoreVarBlocks
  - NumPy reference LD scores for test genotype data
- Deliverables:
  - `ldsc_jax/core/ldscore.py::compute_ld_scores`
  - Block-based correlation computation
  - Chunked processing for memory efficiency
- Files expected to change:
  - `ldsc_jax/core/ldscore.py`
  - `tests/test_ldscore_parity.py`
- TDD requirement:
  - failing test: `test_compute_ld_scores_parity` fails (function not implemented)
  - minimal implementation: port LD score computation from NumPy to JAX
  - passing test: LD scores match reference within `rtol=1e-5, atol=1e-8`
- Verification commands:
  - `pytest tests/test_ldscore_parity.py::test_compute_ld_scores_parity -v`
<!-- END_TASK_2 -->

## Phase Verification
```text
pytest tests/test_plink_parity.py -v -> all pass
pytest tests/test_ldscore_parity.py -v -> all pass
python -c "from ldsc_jax.ingress.plink import read_plink" -> exit 0
python -c "from ldsc_jax.core.ldscore import compute_ld_scores" -> exit 0
```

## Review Gate
1. Always run `scientific-code-reviewer` with this phase scope.
2. Apply reviewers from profile baseline:
   - `numerics`: add `numerics-interface-auditor`
3. Escalate reviewers when touched surfaces require them:
   - boundary-contract change -> `scientific-architecture-reviewer` (Polars at ingress)
   - numerics change -> `numerics-interface-auditor` (already included)
4. Evaluate boundary findings against `compact-workflow` architecture profile.
5. Resolve blocking findings before phase status is `completed`.

## Completion Checklist
- [ ] All task-level failing tests observed before implementation.
- [ ] All phase verification commands pass.
- [ ] Parity tests verify `rtol=1e-5, atol=1e-8` tolerance.
- [ ] Polars used at ingress boundary, JAX arrays in core.
- [ ] Review findings resolved or explicitly accepted as non-blocking risk.
- [ ] AC and test traceability updated in implementation plan README.
