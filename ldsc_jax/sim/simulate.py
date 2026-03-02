"""Simulation utilities for generating synthetic GWAS data.

This module provides functions to simulate GWAS summary statistics
following the LDSC model for testing and validation purposes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from ldsc_jax.sim.types import SimulatedH2Data, SimulatedRGData
from ldsc_jax.core.weights import hsq_weights, gencov_weights


def simulate_h2(
    key: Array,
    n_snps: int,
    n_samples: int,
    h2: float,
    intercept: float = 1.0,
    n_blocks: int = 200,
) -> SimulatedH2Data:
    """Simulate GWAS summary statistics for heritability estimation.

    Generates synthetic chi-squared statistics following the LDSC model:
        E[chi^2] = N * h^2 * l / M + intercept

    where N is sample size, h^2 is heritability, l is LD score, M is number
    of SNPs, and intercept captures confounding (default 1.0 for no confounding).

    The simulation proceeds as:
    1. Generate LD scores from chi-squared(1) distribution scaled to typical range
    2. Compute expected chi-squared under the LDSC model
    3. Generate chi-squared statistics with mean equal to expected value
    4. Compute regression weights using hsq_weights from Phase 3

    Args:
        key: JAX PRNG key for reproducibility.
        n_snps: Number of SNPs to simulate.
        n_samples: GWAS sample size.
        h2: True SNP heritability.
        intercept: True intercept (default 1.0).
        n_blocks: Number of jackknife blocks (for weight calculation).

    Returns:
        SimulatedH2Data with all inputs needed for estimate_h2.
    """
    # Split key for different random operations
    key1, key2 = jax.random.split(key, 2)

    # Generate LD scores from chi-squared(df=1) distribution
    # Scale to typical LD score range (roughly 1 to 100+)
    # Formula: ld_scores = chi2(1) * 10 + 1 (ensuring positive and reasonable range)
    ld_scores_raw = jax.random.chisquare(key1, df=1, shape=(n_snps,))
    ld_scores = ld_scores_raw * 10.0 + 1.0  # (n_snps,)

    # Reshape to (n_snps, 1) for consistency with LDSC interface
    ld_scores = ld_scores.reshape(-1, 1)

    # Compute expected chi-squared under LDSC model:
    # E[chi^2] = N * h^2 * l / M + intercept
    expected_chisq = n_samples * h2 * ld_scores / n_snps + intercept

    # Generate chi-squared statistics
    # Method: expected * chi2(df=1) gives mean = expected (since E[chi2(1)] = 1)
    # This produces chi-squared distributed values with the correct expected value
    chisq_multiplier = jax.random.chisquare(key2, df=1, shape=(n_snps, 1))
    chisq = expected_chisq * chisq_multiplier

    # Ensure chi-squared values are strictly positive (floor at small value)
    chisq = jnp.maximum(chisq, 1e-10)

    # Sample sizes are constant across all SNPs
    sample_sizes = jnp.full((n_snps, 1), float(n_samples))

    # M annotation is just the number of SNPs for single-annotation case
    m_annot = jnp.array([[float(n_snps)]])

    # Compute regression weights using hsq_weights from Phase 3
    # Use the true h2 as initial estimate for weight calculation
    weights = hsq_weights(
        ld_scores=ld_scores,
        n=sample_sizes,
        m=m_annot,
        h2_init=h2 if h2 > 0 else 0.5,  # Use 0.5 default if h2=0
        intercept=intercept,
    )

    return SimulatedH2Data(
        chisq=chisq,
        ld_scores=ld_scores,
        sample_sizes=sample_sizes,
        weights=weights,
        m_annot=m_annot,
        true_h2=h2,
        true_intercept=intercept,
    )


def simulate_rg(
    key: Array,
    n_snps: int,
    n_samples_1: int,
    n_samples_2: int,
    h2_1: float,
    h2_2: float,
    rg: float,
    intercept: float = 1.0,
    n_blocks: int = 200,
) -> SimulatedRGData:
    """Simulate bivariate GWAS summary statistics for genetic correlation.

    Generates paired Z-scores following the bivariate LDSC model where
    the cross-trait covariance is proportional to genetic correlation (rg).

    The bivariate model relates cross-trait Z-score covariance to rg:
        E[Z1 * Z2] = sqrt(N1 * N2) * rg * sqrt(h2_1 * h2_2) * l / M

    The simulation generates correlated Z-scores using a factor model:
    - A common genetic factor captures shared heritability (scaled by rg)
    - Trait-specific factors capture unique genetic variance
    - Noise terms capture environmental/sampling variance

    Args:
        key: JAX PRNG key for reproducibility.
        n_snps: Number of SNPs to simulate.
        n_samples_1: Sample size for trait 1.
        n_samples_2: Sample size for trait 2.
        h2_1: True heritability for trait 1.
        h2_2: True heritability for trait 2.
        rg: True genetic correlation between traits (-1 to 1).
        intercept: True intercept (default 1.0).
        n_blocks: Number of jackknife blocks (for weight calculation).

    Returns:
        SimulatedRGData with all inputs needed for estimate_rg.
    """
    # Split key for different random operations
    key1, key2, key3, key4, key5 = jax.random.split(key, 5)

    # Generate LD scores from chi-squared(df=1) distribution
    # Scale to typical LD score range (roughly 1 to 100+)
    ld_scores_raw = jax.random.chisquare(key1, df=1, shape=(n_snps,))
    ld_scores = ld_scores_raw * 10.0 + 1.0  # (n_snps,)

    # Reshape to (n_snps, 1) for consistency with LDSC interface
    ld_scores = ld_scores.reshape(-1, 1)

    # Generate correlated Z-scores using a factor model approach
    # For two traits with genetic correlation rg:
    # Z1 = sqrt(h2_1) * [rg * g_common + sqrt(1-rg^2) * g_specific_1] + noise_1
    # Z2 = sqrt(h2_2) * [rg * g_common + sqrt(1-rg^2) * g_specific_2] + noise_2
    #
    # This produces:
    # - Var(genetic_1) = h2_1 * (rg^2 + 1-rg^2) = h2_1
    # - Var(genetic_2) = h2_2 * (rg^2 + 1-rg^2) = h2_2
    # - Cov(genetic_1, genetic_2) = sqrt(h2_1*h2_2) * rg

    # Common genetic component shared across traits
    g_common = jax.random.normal(key2, shape=(n_snps, 1))

    # Trait-specific genetic components (unique to each trait)
    g_specific_1 = jax.random.normal(key3, shape=(n_snps, 1))
    g_specific_2 = jax.random.normal(key4, shape=(n_snps, 1))

    # Environmental/noise components
    noise = jax.random.normal(key5, shape=(n_snps, 2))
    noise_1 = noise[:, 0:1]
    noise_2 = noise[:, 1:2]

    # Scale genetic effects by LD scores (higher LD = more signal)
    # This models the relationship E[Z^2] ~ N * h2 * l / M
    ld_scaling = jnp.sqrt(ld_scores / n_snps)

    # Handle edge case where |rg| could be 1 (avoid sqrt of negative)
    rg_squared = jnp.clip(rg**2, 0.0, 1.0)
    orthogonal_weight = jnp.sqrt(1.0 - rg_squared)

    # Construct genetic components for each trait
    # rg determines how much of the genetic effect is shared vs unique
    genetic_1 = jnp.sqrt(h2_1) * ld_scaling * (
        rg * g_common + orthogonal_weight * g_specific_1
    )
    genetic_2 = jnp.sqrt(h2_2) * ld_scaling * (
        rg * g_common + orthogonal_weight * g_specific_2
    )

    # Scale by sqrt(N) to convert to Z-score scale
    # Under LDSC model: E[Z^2] = N * h2 * l / M + 1
    # So Z ~ N(0, sqrt(N * h2 * l / M + 1))
    z1 = jnp.sqrt(float(n_samples_1)) * genetic_1 + jnp.sqrt(intercept) * noise_1
    z2 = jnp.sqrt(float(n_samples_2)) * genetic_2 + jnp.sqrt(intercept) * noise_2

    # Sample sizes are constant across all SNPs
    n1 = jnp.full((n_snps, 1), float(n_samples_1))
    n2 = jnp.full((n_snps, 1), float(n_samples_2))

    # M annotation is just the number of SNPs for single-annotation case
    m_annot = jnp.array([[float(n_snps)]])

    # Compute regression weights for bivariate analysis
    # First compute hsq weights for each trait
    w1 = hsq_weights(
        ld_scores=ld_scores,
        n=n1,
        m=m_annot,
        h2_init=h2_1 if h2_1 > 0 else 0.5,
        intercept=intercept,
    )
    w2 = hsq_weights(
        ld_scores=ld_scores,
        n=n2,
        m=m_annot,
        h2_init=h2_2 if h2_2 > 0 else 0.5,
        intercept=intercept,
    )

    # Combine weights using gencov_weights (geometric mean)
    weights = gencov_weights(
        ld_scores=ld_scores,
        w1=w1,
        w2=w2,
        n1=n1,
        n2=n2,
        intercept=0.0,  # Cross-trait intercept
    )

    return SimulatedRGData(
        z1=z1,
        z2=z2,
        ld_scores=ld_scores,
        n1=n1,
        n2=n2,
        weights=weights,
        m_annot=m_annot,
        true_h2_1=h2_1,
        true_h2_2=h2_2,
        true_rg=rg,
        true_intercept=intercept,
    )
