# LDSC JAX Port Design

**Status:** Approved for Implementation

## Summary

This project ports the LDSC (Linkage Disequilibrium Score Regression) statistical genetics toolkit from its original NumPy implementation to JAX, creating a new `ldsc-jax` Python package. LDSC is a method for estimating heritability and genetic correlation from GWAS summary statistics using LD score regression. The port targets the core functionality: summary statistics munging, LD score computation from Plink genotype files, heritability estimation, and genetic correlation estimation between traits.

The implementation follows a Functional Core, Imperative Shell (FCIS) architecture that cleanly separates concerns. Pure JAX functions in the `core/` module handle all numerical computation—jackknife resampling, iteratively reweighted least squares, and regression estimation—while the `ingress/` module uses Polars for file I/O, converting tabular data to JAX arrays at well-defined boundaries. A thin CLI shell built with Typer exposes all functionality through subcommands (`munge`, `ldscore`, `h2`, `rg`). Validation relies on two complementary strategies: strict numerical parity tests against the reference implementation (within `rtol=1e-5, atol=1e-8`) and simulation-based recovery tests that verify the estimators correctly recover known parameters from synthetic data. The project is structured as an 8-phase build progressing from foundational types through jackknife/IRWLS primitives, regression core, LD score computation, ingress/munging, simulation, CLI integration, and final polish.

## Definition of Done

1. **A Python package `ldsc-jax`** implementing:
   - Summary statistics munging (`munge` subcommand)
   - LD Score computation from Plink BED files (`ldscore` subcommand)
   - Heritability estimation (`h2` subcommand)
   - Genetic correlation estimation (`rg` subcommand)

2. **Strict numerical parity** with the original `bulik/ldsc` implementation:
   - All outputs match within `rtol=1e-5`, `atol=1e-8`
   - Parity test suite comparing JAX vs NumPy outputs on reference data

3. **FCIS architecture** with:
   - Pure JAX functional core for all numerics (LD scores, regression, jackknife)
   - Polars-based ingress for tabular data (sumstats, LD score files)
   - Thin CLI shell with subcommands

4. **Simulation-based validation** with:
   - `simulate_h2` and `simulate_rg` APIs per kickoff contract
   - Parameter recovery tests (h², intercept, rg)
   - NumPy parity tests on identical random seeds

5. **Testing infrastructure**:
   - pytest + hypothesis for property-based tests
   - Parity tests against reference NumPy implementation
   - Simulation recovery tests

## Scientific Kickoff Handoff

**Mode**: `existing-codebase-port`

**Readiness State**:
- `model_path_decided`: yes
- `codebase_investigation_complete_if_port`: yes
- `simulation_contract_complete_if_in_scope`: yes

**Source Pin**:
- Repository: https://github.com/bulik/ldsc
- Commit: `2fdeeb3b44379408794154993dbd6101b8946b7e`
- Date: 2026-01-16

**Parity Targets**:
- Tolerance: `rtol=1e-5`, `atol=1e-8`
- Scope: Full numerical parity for all included components

**Exclusions**:
1. Partitioned heritability (`--h2-cts`, `cell_type_specific`)
2. Plotting utilities
3. Python 2 compatibility code

**Key Evidence**:
- 8 modules, ~4,154 LOC to port
- Simulation contract defined with h²/rg recovery tests
- NumPy→JAX translation points documented

## Acceptance Criteria

### ldsc-jax-port.AC1: Package Installation and Structure
- **ldsc-jax-port.AC1.1 Success:** `pip install -e .` succeeds and `import ldsc_jax` works
- **ldsc-jax-port.AC1.2 Success:** All submodules importable (`ldsc_jax.core`, `ldsc_jax.ingress`, `ldsc_jax.cli`)
- **ldsc-jax-port.AC1.3 Success:** `py.typed` marker present for PEP 561 compliance
- **ldsc-jax-port.AC1.4 Failure:** Import fails gracefully with clear error if JAX not installed

### ldsc-jax-port.AC2: Numerical Parity
- **ldsc-jax-port.AC2.1 Success:** `block_jackknife` output matches NumPy reference within `rtol=1e-5, atol=1e-8`
- **ldsc-jax-port.AC2.2 Success:** `ratio_jackknife` output matches NumPy reference within tolerance
- **ldsc-jax-port.AC2.3 Success:** `irwls` converges to same solution as NumPy reference
- **ldsc-jax-port.AC2.4 Success:** `estimate_h2` returns h², SE, intercept matching reference
- **ldsc-jax-port.AC2.5 Success:** `estimate_rg` returns rg, SE, z-score, p-value matching reference
- **ldsc-jax-port.AC2.6 Success:** `compute_ld_scores` from BED files matches reference LD scores
- **ldsc-jax-port.AC2.7 Success:** Munged summary statistics (Z-scores, filtering) match reference output
- **ldsc-jax-port.AC2.8 Failure:** Parity test fails clearly when tolerance exceeded, showing actual vs expected

### ldsc-jax-port.AC3: Simulation Validation
- **ldsc-jax-port.AC3.1 Success:** `simulate_h2` generates data that recovers true h² within 2 SE (100 simulations)
- **ldsc-jax-port.AC3.2 Success:** `simulate_rg` generates data that recovers true rg within 2 SE
- **ldsc-jax-port.AC3.3 Success:** Intercept recovery test passes (mean estimate within 2 SE of true value)
- **ldsc-jax-port.AC3.4 Success:** Same JAX PRNG key produces identical simulation output (deterministic replay)
- **ldsc-jax-port.AC3.5 Edge:** h²=0 edge case: confidence interval includes 0

### ldsc-jax-port.AC4: CLI Functionality
- **ldsc-jax-port.AC4.1 Success:** `ldsc-jax munge` produces valid .sumstats.gz output
- **ldsc-jax-port.AC4.2 Success:** `ldsc-jax ldscore` computes LD scores from BED files
- **ldsc-jax-port.AC4.3 Success:** `ldsc-jax h2` estimates heritability with correct output format
- **ldsc-jax-port.AC4.4 Success:** `ldsc-jax rg` estimates genetic correlation between two traits
- **ldsc-jax-port.AC4.5 Failure:** Invalid input files produce clear error message (not stack trace)
- **ldsc-jax-port.AC4.6 Failure:** Missing required arguments show help text

### ldsc-jax-port.AC5: Architecture Compliance
- **ldsc-jax-port.AC5.1 Success:** All `core/` modules are pure JAX (no I/O, no side effects)
- **ldsc-jax-port.AC5.2 Success:** All file I/O confined to `ingress/` and `cli/` modules
- **ldsc-jax-port.AC5.3 Success:** Polars DataFrames converted to JAX arrays at ingress boundary
- **ldsc-jax-port.AC5.4 Success:** `jax.config.update("jax_enable_x64", True)` enabled for float64 precision

## Glossary

- **LDSC (Linkage Disequilibrium Score Regression)**: A statistical method that uses LD scores to estimate SNP heritability and genetic correlation from GWAS summary statistics, without requiring individual-level genotype data.

- **LD Score**: A per-SNP measure of how much linkage disequilibrium exists around that SNP; computed as the sum of squared correlations with neighboring SNPs within a window.

- **Heritability (h²)**: The proportion of phenotypic variance in a trait that is attributable to genetic variation; LDSC estimates SNP heritability from GWAS summary statistics.

- **Genetic Correlation (rg)**: A measure of shared genetic architecture between two traits; ranges from -1 to 1 and indicates whether the same genetic variants influence both traits in the same or opposite directions.

- **GWAS (Genome-Wide Association Study)**: A study design that scans genetic variants across individuals to identify associations with a trait or disease.

- **Summary Statistics**: Aggregated GWAS results (effect sizes, standard errors, p-values, sample sizes) published per SNP, enabling meta-analysis without sharing individual data.

- **SNP (Single Nucleotide Polymorphism)**: A single base-pair variation in DNA; the unit of genetic variation analyzed in GWAS and LDSC.

- **Plink BED/BIM/FAM**: A binary file format trio for storing genotype data; BED contains genotypes, BIM contains variant metadata, FAM contains sample metadata.

- **Block Jackknife**: A resampling method that estimates standard errors by repeatedly leaving out contiguous blocks of data and recalculating the statistic.

- **IRWLS (Iteratively Reweighted Least Squares)**: An optimization algorithm that fits weighted regression by iteratively updating weights based on residuals.

- **FCIS (Functional Core, Imperative Shell)**: An architecture pattern separating pure, side-effect-free computation (core) from I/O and state management (shell).

- **JAX**: A Google library for high-performance numerical computing with automatic differentiation, JIT compilation, and GPU/TPU support.

- **Polars**: A fast DataFrame library for Python, used here for tabular data ingress.

- **Typer**: A Python library for building CLI applications with type hints.

- **Equinox**: A JAX library providing neural network modules and PyTree utilities; referenced in project conventions though minimally used here.

- **rtol / atol**: Relative and absolute tolerance parameters for floating-point comparison; `rtol=1e-5, atol=1e-8` means values must match within 0.001% relative error or 10⁻⁸ absolute error.

- **Lambda GC (λGC)**: A measure of genomic inflation; the median chi-squared statistic divided by the expected median, indicating population stratification or polygenicity.

- **Intercept**: In LDSC regression, the y-intercept estimates confounding bias (e.g., population stratification); an intercept of 1 indicates no confounding.

- **Z-score**: Standardized effect size (effect divided by standard error); used in genetic correlation estimation.

- **Chi-squared statistic**: The square of the Z-score; the dependent variable in LD score regression.

- **PEP 561 / py.typed**: A Python standard for declaring type annotation support; the `py.typed` marker file signals that a package includes inline type hints.

- **Hypothesis**: A Python library for property-based testing that generates test cases automatically.

- **PRNG key**: JAX's explicit random number generator state; required for reproducible stochastic operations.

## Architecture

Port of the Bulik-Sullivan LDSC implementation from NumPy to JAX/Equinox following FCIS (Functional Core, Imperative Shell) architecture.

### Package Structure

```
ldsc_jax/
├── __init__.py           # Public API exports
├── ingress/              # Imperative Shell: Polars-based file parsing
│   ├── __init__.py
│   ├── sumstats.py       # Parse .sumstats.gz → pl.DataFrame
│   ├── ldscore.py        # Parse .l2.ldscore → pl.DataFrame
│   ├── plink.py          # Parse BED/BIM/FAM → canonical arrays
│   └── types.py          # Ingress type definitions
├── core/                 # Functional Core: Pure JAX numerics
│   ├── __init__.py
│   ├── ldscore.py        # LD Score computation
│   ├── regression.py     # Hsq, Gencov, RG estimation
│   ├── jackknife.py      # Block jackknife, ratio jackknife
│   ├── irwls.py          # Iteratively reweighted least squares
│   ├── weights.py        # Weight functions
│   └── stats.py          # Statistical helpers (norm.isf, chi2.sf)
├── munge/                # Summary statistics preprocessing
│   ├── __init__.py
│   └── munge.py          # munge_sumstats logic
├── sim/                  # Simulation for validation
│   ├── __init__.py
│   └── simulate.py       # simulate_h2, simulate_rg
├── cli/                  # Thin CLI shell
│   ├── __init__.py
│   └── main.py           # Typer app with subcommands
└── py.typed              # PEP 561 marker
```

### Data Flow

```
Ingress Layer (Polars)          Core Layer (JAX)           Output
─────────────────────           ────────────────           ──────
.sumstats.gz ─────────┐
                      ├──────▶ regression.estimate_h2 ──▶ HsqResult
.l2.ldscore.gz ───────┤        regression.estimate_rg ──▶ RGResult
                      │
BED/BIM/FAM ──────────┴──────▶ ldscore.compute_ld_scores ──▶ LD scores
```

### Core API Contracts

```python
# core/regression.py
def estimate_h2(
    chisq: Array,               # (n_snps, 1) chi-squared statistics
    ld_scores: Array,           # (n_snps, n_annot) LD scores
    weights: Array,             # (n_snps, 1) regression weights
    sample_sizes: Array,        # (n_snps, 1) per-SNP sample sizes
    m_annot: Array,             # (1, n_annot) number of SNPs per annotation
    n_blocks: int = 200,
    intercept: float | None = None,
    two_step: float | None = None,
) -> HsqResult

def estimate_rg(
    z1: Array, z2: Array,       # (n_snps, 1) Z-scores
    ld_scores: Array,
    weights: Array,
    n1: Array, n2: Array,
    m_annot: Array,
    n_blocks: int = 200,
) -> RGResult

# core/ldscore.py
def compute_ld_scores(
    genotypes: Array,           # (n_indiv, n_snps) normalized
    block_left: Array,          # (n_snps,) left block boundaries
    chunk_size: int = 50,
    annot: Array | None = None,
) -> Array                      # (n_snps, n_annot)

# core/jackknife.py
def block_jackknife(
    x: Array, y: Array,
    n_blocks: int,
    separators: Array | None = None,
) -> JackknifeResult

def ratio_jackknife(
    est: Array,
    numer_delete_values: Array,
    denom_delete_values: Array,
) -> JackknifeResult
```

### Result Types

```python
from typing import NamedTuple

class HsqResult(NamedTuple):
    h2: float                   # Heritability estimate
    h2_se: float                # Standard error
    intercept: float            # Intercept estimate
    intercept_se: float         # Intercept SE
    lambda_gc: float            # Lambda GC
    mean_chisq: float           # Mean chi-squared
    coef: Array                 # (n_annot,) coefficients
    coef_se: Array              # (n_annot,) coefficient SEs
    delete_values: Array        # (n_blocks, n_annot) jackknife delete values

class RGResult(NamedTuple):
    rg: float                   # Genetic correlation
    rg_se: float                # Standard error
    z: float                    # Z-score
    p: float                    # P-value
    hsq1: HsqResult             # Trait 1 heritability
    hsq2: HsqResult             # Trait 2 heritability
    gencov: GencovResult        # Genetic covariance
```

## Existing Patterns

This is a greenfield port; no existing JAX patterns in the project. The design follows:

- **FCIS pattern**: Pure JAX numerics in `core/`, I/O in `ingress/` and `cli/`
- **Reference implementation**: Structure mirrors `bulik/ldsc` module organization for easier parity comparison
- **JAX idioms**: Explicit PRNG keys, immutable arrays, functional transformations

## Implementation Phases

<!-- START_PHASE_1 -->
### Phase 1: Foundation

**Goal:** Project scaffolding and core type definitions

**Components:**
- `pyproject.toml` — Python 3.10+, JAX, Polars, Typer dependencies
- `ldsc_jax/__init__.py` — Package initialization
- `ldsc_jax/core/types.py` — Result types (HsqResult, RGResult, JackknifeResult, GencovResult)
- `ldsc_jax/core/stats.py` — JAX implementations of `norm.isf`, `chi2.sf`

**Dependencies:** None

**Done when:** Package installs, imports succeed, type definitions available
<!-- END_PHASE_1 -->

<!-- START_PHASE_2 -->
### Phase 2: Jackknife and IRWLS

**Goal:** Block jackknife and iteratively reweighted least squares

**Components:**
- `ldsc_jax/core/jackknife.py` — `block_jackknife`, `ratio_jackknife` functions
- `ldsc_jax/core/irwls.py` — `irwls` function with weight updates
- `tests/test_jackknife_parity.py` — Parity tests against NumPy reference
- `tests/test_irwls_parity.py` — Parity tests against NumPy reference

**Dependencies:** Phase 1 (types, stats)

**Done when:** Jackknife and IRWLS match NumPy reference within `rtol=1e-5, atol=1e-8`
<!-- END_PHASE_2 -->

<!-- START_PHASE_3 -->
### Phase 3: Regression Core

**Goal:** Heritability and genetic correlation estimation

**Components:**
- `ldsc_jax/core/weights.py` — Hsq and Gencov weight functions
- `ldsc_jax/core/regression.py` — `estimate_h2`, `estimate_rg`, `estimate_gencov`
- `tests/test_regression_parity.py` — Parity tests for h² and rg estimates

**Dependencies:** Phase 2 (jackknife, IRWLS)

**Done when:** h² and rg estimates match NumPy reference within tolerance; SEs match
<!-- END_PHASE_3 -->

<!-- START_PHASE_4 -->
### Phase 4: LD Score Computation

**Goal:** Compute LD scores from genotype data

**Components:**
- `ldsc_jax/ingress/plink.py` — BED/BIM/FAM parsing, genotype normalization
- `ldsc_jax/core/ldscore.py` — `compute_ld_scores` with block-based correlation
- `tests/test_ldscore_parity.py` — Parity tests for LD score computation

**Dependencies:** Phase 1 (types)

**Done when:** LD scores from BED files match NumPy reference within tolerance
<!-- END_PHASE_4 -->

<!-- START_PHASE_5 -->
### Phase 5: Ingress and Munging

**Goal:** Summary statistics preprocessing and file parsing

**Components:**
- `ldsc_jax/ingress/sumstats.py` — Parse .sumstats.gz files
- `ldsc_jax/ingress/ldscore.py` — Parse .l2.ldscore files
- `ldsc_jax/munge/munge.py` — Summary statistics munging pipeline
- `tests/test_munge_parity.py` — Parity tests for munged output

**Dependencies:** Phase 1 (types)

**Done when:** Munged output matches NumPy reference; Z-scores computed correctly
<!-- END_PHASE_5 -->

<!-- START_PHASE_6 -->
### Phase 6: Simulation

**Goal:** Synthetic data generation for validation

**Components:**
- `ldsc_jax/sim/simulate.py` — `simulate_h2`, `simulate_rg` per kickoff contract
- `tests/test_simulation_recovery.py` — Parameter recovery tests (h², rg, intercept)

**Dependencies:** Phase 3 (regression)

**Done when:** Simulated data recovers true parameters within expected variance
<!-- END_PHASE_6 -->

<!-- START_PHASE_7 -->
### Phase 7: CLI and Integration

**Goal:** Command-line interface and end-to-end workflows

**Components:**
- `ldsc_jax/cli/main.py` — Typer app with `munge`, `ldscore`, `h2`, `rg` subcommands
- `tests/test_cli_integration.py` — End-to-end CLI tests

**Dependencies:** Phases 3, 4, 5 (all core functionality)

**Done when:** CLI commands produce correct output; end-to-end tests pass
<!-- END_PHASE_7 -->

<!-- START_PHASE_8 -->
### Phase 8: Polish

**Goal:** Documentation, type annotations, and performance verification

**Components:**
- Type annotations (mypy clean)
- Docstrings for public API
- Performance comparison vs NumPy reference

**Dependencies:** Phase 7 (all functionality complete)

**Done when:** mypy passes, docstrings present, no performance regressions
<!-- END_PHASE_8 -->

## Additional Considerations

**Numerical precision:** JAX uses float32 by default. Enable float64 via `jax.config.update("jax_enable_x64", True)` at module load to match NumPy precision.

**Memory efficiency:** Original LDSC uses chunked processing for large genotype files. Port should preserve this pattern using `jax.lax.scan` or explicit chunking.

**Testing fixtures:** Use reference data from `bulik/ldsc/test/simulate_test/` for parity tests. Generate additional fixtures with original NumPy code to cover edge cases.
