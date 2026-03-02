# Scientific Kickoff: LDSC JAX Port

## Mode

**`existing-codebase-port`**

## Readiness State

- `model_path_decided`: **yes**
- `codebase_investigation_complete_if_port`: **yes**
- `simulation_contract_complete_if_in_scope`: **yes**

---

## Source Pin

- **Repository**: https://github.com/bulik/ldsc
- **Commit**: `2fdeeb3b44379408794154993dbd6101b8946b7e`
- **Date**: 2026-01-16

## Parity Targets

- **Tolerance**: Strict (`rtol=1e-5`, `atol=1e-8`)
- **Scope**: Full numerical parity for all included components

## Exclusions

1. Partitioned heritability (`--h2-cts`, `cell_type_specific`)
2. Plotting utilities
3. Python 2 compatibility code

---

## Codebase Investigation Findings

### Components to Port

| Module | LOC | Purpose |
|--------|-----|---------|
| `munge_sumstats.py` | 746 | Summary stats preprocessing, Z-score computation |
| `ldscore/ldscore.py` | 416 | LD Score computation from genotypes (Plink BED) |
| `ldscore/regressions.py` | 744 | `Hsq`, `Gencov`, `RG` estimation classes |
| `ldscore/jackknife.py` | 515 | Block jackknife SE estimation |
| `ldscore/irwls.py` | 197 | Iteratively re-weighted least squares |
| `ldscore/parse.py` | 293 | File parsing (LD scores, annotations, Plink) |
| `ldscore/sumstats.py` | 582 | `estimate_h2`, `estimate_rg` orchestration |
| `ldsc.py` | 661 | Main CLI entry point |

**Total**: ~4,154 lines of NumPy/Pandas code

### Key Numerical Algorithms

1. **LD Score computation** (`ldscore.py:121-241`)
   - Block-based correlation matrix accumulation
   - Unbiased L² estimator: `r² - (1-r²)/(n-2)`
   - Variable block sizes based on genetic/physical distance

2. **IRWLS regression** (`irwls.py:76-129`)
   - 2 iterations of weight updates
   - Final weighted least squares via `np.linalg.lstsq`
   - Block jackknife on weighted data

3. **Heritability weights** (`regressions.py:498-535`)
   - `w = 1 / (2 × (intercept + c×ld)² × w_ld)`
   - Heteroscedasticity correction × LD weight

4. **Block jackknife** (`jackknife.py:264-426`)
   - Fast: XᵀX/XᵀY block values → delete values
   - Pseudovalues: `n×θ̂ - (n-1)×θ̂₋ᵢ`
   - Covariance: `cov(pseudovalues)/n`

5. **Ratio jackknife** (`jackknife.py:429-514`)
   - For `rg = gencov / sqrt(h2₁ × h2₂)`
   - Propagates uncertainty through ratio

### NumPy/SciPy → JAX Translation Points

| NumPy/SciPy | JAX Equivalent | Notes |
|-------------|----------------|-------|
| `np.linalg.lstsq` | `jnp.linalg.lstsq` | Direct |
| `np.linalg.solve` | `jnp.linalg.solve` | Direct |
| `np.linalg.cond` | `jnp.linalg.cond` | Direct |
| `scipy.stats.norm.isf` | Custom or `jax.scipy.stats.norm.ppf` | Inverse survival |
| `scipy.stats.chi2.sf` | `1 - jax.scipy.stats.chi2.cdf` | Survival function |
| `np.matrix` | `jnp.array` | Deprecated in NumPy |
| `xrange` | `range` | Python 2 artifact |

### Data Flow

```
┌─────────────────┐     ┌─────────────────┐
│ munge_sumstats  │────▶│ .sumstats.gz    │
│ (preprocessing) │     │ (SNP, Z, N, A1) │
└─────────────────┘     └────────┬────────┘
                                 │
┌─────────────────┐              ▼
│ Plink BED/BIM   │────▶┌─────────────────┐
│ (genotypes)     │     │ ldsc.py         │
└─────────────────┘────▶│ (orchestration) │
         │              └────────┬────────┘
         ▼                       │
┌─────────────────┐              ▼
│ LD Score comp   │     ┌─────────────────┐
│ (ldscore.py)    │────▶│ Regression      │
└─────────────────┘     │ (regressions.py)│
                        └────────┬────────┘
                                 │
                                 ▼
                        ┌─────────────────┐
                        │ h², rg, SE      │
                        │ (estimates)     │
                        └─────────────────┘
```

---

## Simulation Contract

### Model Specification

**LDSC Regression Model:**
- **Heritability**: `E[χ²_j] = N × h² × ℓ_j / M + 1 + Na`
- **Genetic Covariance**: `E[z₁z₂] = √(N₁N₂) × ρ_g × ℓ_j / M + ρ_s`
- **Genetic Correlation**: `r_g = ρ_g / √(h²₁ × h²₂)`

### Simulate API

```python
@dataclass
class LDSCSimConfig:
    n_snps: int           # M
    n_indiv: int          # N
    h2_true: float        # True heritability (0-1)
    intercept: float = 1.0
    ld_mean: float = 100.0
    ld_std: float = 50.0

def simulate_h2(
    config: LDSCSimConfig,
    key: jax.random.PRNGKey,
) -> tuple[Array, Array, Array]:
    """Returns (z_scores, ld_scores, sample_sizes)"""

def simulate_rg(
    config: LDSCSimConfigRG,
    key: jax.random.PRNGKey,
) -> tuple[Array, Array, Array, Array, Array]:
    """Returns (z1, z2, ld_scores, n1, n2)"""
```

### Generative Process

```
ℓ_j ~ |N(ld_mean, ld_std)|           # LD scores
ε_j ~ N(0, 1)                         # Base noise
σ²_j = intercept + N × h² × ℓ_j / M   # Model variance
z_j = ε_j × √(σ²_j)                   # Scaled Z-scores
```

### RNG Contract

- Explicit JAX PRNG keys required
- Deterministic replay: `same key → same output`
- Split keys for LD generation vs Z-score generation

### Assumption-Alignment Matrix

| Inferential Assumption | Simulation Rule | Mismatch Risk |
|------------------------|-----------------|---------------|
| E[χ²] = 1 + Nℓh²/M | σ² = int + Nℓh²/M | None |
| LD independent of effects | LD drawn independently | None |
| Constant sample size | N constant | Low |
| No stratification | intercept = 1 | Controllable |
| Gaussian effects | ε ~ N(0,1) | Low (CLT) |

### Validation Experiments

| Experiment | Description | Pass Criterion |
|------------|-------------|----------------|
| h² Recovery | 100 sims, h²=0.3 | Mean ĥ² within 2 SE of 0.3 |
| Intercept Recovery | intercept=1.2 | Mean î within 2 SE of 1.2 |
| rg Recovery | rg=0.5 | Mean r̂g within 2 SE of 0.5 |
| Zero h² Edge | h²=0 | CI includes 0 |
| NumPy Parity | Same seed/config | rtol=1e-5, atol=1e-8 |

---

## Technology Stack

- **Target**: JAX + Equinox
- **CLI**: Typer or Click (thin shell)
- **Data ingress**: Canonical JAX arrays from CSV/Plink
- **Testing**: pytest + hypothesis (property-based)

---

## Kickoff Status

**COMPLETE** - Ready for design planning handoff.

All required gates passed:
- [x] Mode selected: `existing-codebase-port`
- [x] Source pinned with commit hash
- [x] Parity targets explicit
- [x] Codebase investigation complete with file-level findings
- [x] Simulation contract explicit with validation experiments
