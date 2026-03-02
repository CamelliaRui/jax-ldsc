"""Weight functions for LDSC regression.

This module implements weight functions used in LD Score Regression to account
for heteroscedasticity. Different weight functions are used for heritability
(hsq) and genetic covariance (gencov) estimation.

The weights are used in the IRWLS algorithm to downweight observations with
higher expected variance under the regression model.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


def hsq_weights(
    ld_scores: Array,
    n: Array,
    m: Array,
    h2_init: float | None = None,
    intercept: float = 1.0,
) -> Array:
    """Compute weights for heritability regression.

    Weights are used to account for heteroscedasticity in LDSC regression.
    The variance of chi-squared statistics increases with LD score and sample
    size, so observations with higher LD * N receive lower weights.

    Formula:
        w_ld = max(1, sum(ld_scores))  # Floor at 1
        hsq_coef = h2_init / sum(m)    # Per-SNP heritability
        het = (w_ld * n * hsq_coef + intercept)^2
        weight = 1 / het

    Args:
        ld_scores: (n_snps, n_annot) LD scores for each SNP and annotation.
        n: (n_snps, 1) sample sizes for each SNP.
        m: (1, n_annot) number of SNPs per annotation.
        h2_init: Initial heritability estimate. If None, defaults to 0.5.
        intercept: Intercept term for the heteroscedasticity model.
            Default is 1.0.

    Returns:
        Array with shape (n_snps, 1) containing regression weights.
    """
    # Sum LD scores across annotations for total LD
    ld_total = jnp.sum(ld_scores, axis=1, keepdims=True)  # (n_snps, 1)

    # Total number of SNPs (sum across annotations)
    m_total = jnp.sum(m)

    # Default h2_init if not provided
    if h2_init is None:
        h2_init = 0.5

    # Per-SNP heritability coefficient
    hsq_coef = h2_init / m_total

    # Floor LD scores at 1 to avoid instability with very low LD scores
    w_ld = jnp.maximum(1.0, ld_total)

    # Heteroscedasticity term: (ld * n * h2_coef + intercept)^2
    het = (w_ld * n * hsq_coef + intercept) ** 2

    # Weights are inverse of heteroscedasticity
    weights = 1.0 / het

    return weights


def gencov_weights(
    ld_scores: Array,
    w1: Array,
    w2: Array,
    n1: Array,
    n2: Array,
    intercept: float = 0.0,
) -> Array:
    """Compute weights for genetic covariance regression.

    Combines weights from both traits using the geometric mean.
    This accounts for the joint heteroscedasticity structure when
    regressing cross-trait statistics.

    Formula:
        weight = sqrt(w1 * w2)

    where w1 and w2 are the hsq weights for traits 1 and 2 respectively.

    Args:
        ld_scores: (n_snps, n_annot) LD scores. Currently unused but included
            for API consistency and potential future extensions.
        w1: (n_snps, 1) heritability weights for trait 1.
        w2: (n_snps, 1) heritability weights for trait 2.
        n1: (n_snps, 1) sample sizes for trait 1. Currently unused but
            included for API consistency.
        n2: (n_snps, 1) sample sizes for trait 2. Currently unused but
            included for API consistency.
        intercept: Covariance intercept. Currently unused but included
            for API consistency. Default is 0.0.

    Returns:
        Array with shape (n_snps, 1) containing regression weights.
    """
    # Geometric mean of the two hsq weights
    # This is symmetric in the two traits
    combined_weights = jnp.sqrt(w1 * w2)

    return combined_weights
