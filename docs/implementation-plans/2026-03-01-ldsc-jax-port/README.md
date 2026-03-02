# LDSC JAX Port Implementation Plan

## Status
Draft

## Metadata
- Date: 2026-03-01
- Slug: ldsc-jax-port
- Source design plan: `docs/design-plans/2026-03-01-ldsc-jax-port.md`
- Working directory: `/Users/camellia/PycharmProjects/scientific_proj`

## Handoff Decision
- Current decision: ready-to-execute
- Ready to execute: yes
- Blocking items: none

## Execution Constraints
- Required workflow: task-level TDD (`failing test -> implementation -> passing test`)
- Architecture profile: `compact-workflow`
- Profile selection rule:
  - `compact-workflow` selected: single-workflow CLI with unified ingress/core/CLI structure
- Boundary invariants:
  - validation and raw-container conversion happen at ingress boundary before numerics
  - numerics entrypoints remain array/PyTree-only (JAX arrays)
  - Polars DataFrames converted to JAX arrays at `ingress/` boundary

## External Dependency Research (When Triggered)
| Claim ID | Related Phase/Task | Claim | Source URL | Access Date | Confidence | Impact on Plan |
| --- | --- | --- | --- | --- | --- | --- |
| N/A | N/A | No external research required - porting existing well-documented codebase | N/A | N/A | high | none |

## Acceptance Criteria Traceability
| AC ID | Design Plan Criterion | Phase | Task IDs | Test IDs | Status |
| --- | --- | --- | --- | --- | --- |
| ldsc-jax-port.AC1.1 | `pip install -e .` succeeds and `import ldsc_jax` works | 1 | 1.1, 1.2 | TEST-001 | pending |
| ldsc-jax-port.AC1.2 | All submodules importable | 1 | 1.2 | TEST-002 | pending |
| ldsc-jax-port.AC1.3 | `py.typed` marker present | 1 | 1.2 | TEST-003 | pending |
| ldsc-jax-port.AC1.4 | Import fails gracefully without JAX | 1 | 1.2 | TEST-004 | pending |
| ldsc-jax-port.AC2.1 | `block_jackknife` matches NumPy reference | 2 | 2.1 | TEST-005 | pending |
| ldsc-jax-port.AC2.2 | `ratio_jackknife` matches NumPy reference | 2 | 2.2 | TEST-006 | pending |
| ldsc-jax-port.AC2.3 | `irwls` converges to same solution | 2 | 2.3 | TEST-007 | pending |
| ldsc-jax-port.AC2.4 | `estimate_h2` returns matching h², SE, intercept | 3 | 3.2 | TEST-008 | pending |
| ldsc-jax-port.AC2.5 | `estimate_rg` returns matching rg, SE, z, p | 3 | 3.3 | TEST-009 | pending |
| ldsc-jax-port.AC2.6 | `compute_ld_scores` matches reference | 4 | 4.2 | TEST-010 | pending |
| ldsc-jax-port.AC2.7 | Munged summary statistics match reference | 5 | 5.3 | TEST-011 | pending |
| ldsc-jax-port.AC2.8 | Parity test fails clearly when tolerance exceeded | 2 | 2.1 | TEST-012 | pending |
| ldsc-jax-port.AC3.1 | `simulate_h2` recovers true h² within 2 SE | 6 | 6.1, 6.3 | TEST-013 | pending |
| ldsc-jax-port.AC3.2 | `simulate_rg` recovers true rg within 2 SE | 6 | 6.2, 6.3 | TEST-014 | pending |
| ldsc-jax-port.AC3.3 | Intercept recovery test passes | 6 | 6.3 | TEST-015 | pending |
| ldsc-jax-port.AC3.4 | Same PRNG key produces identical output | 6 | 6.1, 6.2 | TEST-016 | pending |
| ldsc-jax-port.AC3.5 | h²=0 edge case: CI includes 0 | 6 | 6.3 | TEST-017 | pending |
| ldsc-jax-port.AC4.1 | `ldsc-jax munge` produces valid output | 7 | 7.1 | TEST-018 | pending |
| ldsc-jax-port.AC4.2 | `ldsc-jax ldscore` computes LD scores | 7 | 7.2 | TEST-019 | pending |
| ldsc-jax-port.AC4.3 | `ldsc-jax h2` estimates heritability | 7 | 7.3 | TEST-020 | pending |
| ldsc-jax-port.AC4.4 | `ldsc-jax rg` estimates genetic correlation | 7 | 7.4 | TEST-021 | pending |
| ldsc-jax-port.AC4.5 | Invalid input produces clear error | 7 | 7.5 | TEST-022 | pending |
| ldsc-jax-port.AC4.6 | Missing args show help text | 7 | 7.5 | TEST-023 | pending |
| ldsc-jax-port.AC5.1 | All `core/` modules are pure JAX | 8 | 8.1 | TEST-024 | pending |
| ldsc-jax-port.AC5.2 | All file I/O confined to `ingress/` and `cli/` | 8 | 8.1 | TEST-025 | pending |
| ldsc-jax-port.AC5.3 | Polars → JAX conversion at boundary | 8 | 8.1 | TEST-026 | pending |
| ldsc-jax-port.AC5.4 | `jax_enable_x64` enabled for float64 | 1 | 1.2 | TEST-027 | pending |

## Simulation Validation Traceability
| Validation ID | Design Simulation Requirement | Phase | Task IDs | Test IDs | Status |
| --- | --- | --- | --- | --- | --- |
| SIMVAL-1 | `simulate_h2` generates data recovering true h² | 6 | 6.1, 6.3 | TEST-013 | pending |
| SIMVAL-2 | `simulate_rg` generates data recovering true rg | 6 | 6.2, 6.3 | TEST-014 | pending |
| SIMVAL-3 | Intercept recovery within 2 SE | 6 | 6.3 | TEST-015 | pending |
| SIMVAL-4 | Deterministic replay with same PRNG key | 6 | 6.1, 6.2 | TEST-016 | pending |
| SIMVAL-5 | h²=0 edge case validation | 6 | 6.3 | TEST-017 | pending |

## Phase Index
| Phase | File | Goal | Review Profile | Done Gate |
| --- | --- | --- | --- | --- |
| 1 | `phase_01.md` | Project scaffolding and core type definitions | `minimal` | Package installs, imports succeed |
| 2 | `phase_02.md` | Block jackknife and IRWLS | `numerics` | Parity tests pass (rtol=1e-5, atol=1e-8) |
| 3 | `phase_03.md` | Heritability and genetic correlation estimation | `numerics` | h² and rg estimates match reference |
| 4 | `phase_04.md` | LD Score computation from genotype data | `numerics` | LD scores match reference |
| 5 | `phase_05.md` | Ingress and munging | `api-cli` | Munged output matches reference |
| 6 | `phase_06_simulation_validation.md` | Simulation-based validation | `inference` | Parameter recovery tests pass |
| 7 | `phase_07.md` | CLI and integration | `api-cli` | End-to-end CLI tests pass |
| 8 | `phase_08.md` | Polish (types, docs, performance) | `full` | mypy clean, docstrings present |

## Simulation-Validation Phase Requirement
- Synthetic-data validation scope: `yes` (per design plan)
- Dedicated simulation-validation phase: `phase_06_simulation_validation.md`
- Covers:
  - `simulate_h2` and `simulate_rg` interface implementation
  - seed/reproducibility checks
  - parameter recovery validation (h², rg, intercept)
  - h²=0 edge case validation

## Global Verification Commands
```text
pip install -e . -> exit 0
python -c "import ldsc_jax" -> exit 0
pytest tests/ -v -> all tests pass
mypy ldsc_jax/ -> exit 0 (Phase 8)
```

## Review Checkpoints
1. Run `scientific-code-reviewer` after each phase.
2. Select phase-level baseline reviewers from the phase review profile:
   - `minimal`, `api-cli`, `numerics`, `inference`, `full`.
3. Escalate reviewers from touched surfaces even if phase profile is lower:
   - boundary contracts -> `scientific-architecture-reviewer`
   - numerics changes -> `numerics-interface-auditor`
   - CLI/API changes -> `scientific-cli-api-reviewer`
   - inference-engine or deterministic-solver changes -> `scientific-inference-algorithm-reviewer`
4. Evaluate boundary findings against `compact-workflow` architecture profile.
5. Resolve all blocking findings before continuing.

## Execution Log
| Date | Phase | Status | Evidence |
| --- | --- | --- | --- |
| 2026-03-01 | initialization | ready-to-execute | implementation plan created |
