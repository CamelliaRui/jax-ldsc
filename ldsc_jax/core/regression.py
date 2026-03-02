"""LD Score Regression for heritability and genetic correlation estimation.

This module implements the core LDSC regression functions:
- estimate_h2: SNP heritability estimation
- estimate_gencov: genetic covariance estimation
- estimate_rg: genetic correlation estimation

The main models are:
    E[chi-squared] = N * h2 * ld_score / M + intercept  (heritability)
    E[z1 * z2] = sqrt(N1*N2) * gencov / M * ld_score + intercept  (covariance)
    rg = gencov / sqrt(h2_1 * h2_2)  (correlation)

where:
- chi-squared: GWAS test statistics
- N: sample size
- h2: SNP heritability (to be estimated)
- ld_score: LD scores per SNP
- M: total number of SNPs
- intercept: captures confounding/sample overlap
- gencov: genetic covariance
- rg: genetic correlation
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jax.scipy import stats as jax_stats

from ldsc_jax.core.types import HsqResult, GencovResult, RGResult
from ldsc_jax.core.irwls import irwls
from ldsc_jax.core.weights import hsq_weights


def estimate_h2(
    chisq: Array,
    ld_scores: Array,
    weights: Array,
    sample_sizes: Array,
    m_annot: Array,
    n_blocks: int = 200,
    intercept: float | None = None,
    two_step: float | None = None,
) -> HsqResult:
    """Estimate SNP heritability from GWAS summary statistics.

    Uses LD score regression: E[chi-squared] = N * h2 * ld / M + 1
    where ld is the LD score and M is the number of SNPs.

    The regression is performed using Iteratively Reweighted Least Squares
    (IRWLS) with block jackknife for standard error estimation.

    Args:
        chisq: (n_snps, 1) chi-squared statistics from GWAS.
        ld_scores: (n_snps, n_annot) LD scores for each SNP and annotation.
        weights: (n_snps, 1) initial regression weights (typically from hsq_weights).
        sample_sizes: (n_snps, 1) per-SNP sample sizes.
        m_annot: (1, n_annot) number of SNPs per annotation.
        n_blocks: Number of jackknife blocks for SE estimation. Default 200.
        intercept: If None, estimate intercept. If float, constrain intercept
            to that value (e.g., intercept=1.0 for no confounding).
        two_step: If not None, use two-step estimator. First estimate intercept
            using SNPs with chi-squared < two_step, then estimate h2 with
            constrained intercept. Typical value is 30.

    Returns:
        HsqResult with:
        - h2: heritability estimate (sum of coefficients * M)
        - h2_se: standard error of h2
        - intercept: intercept estimate (or constrained value)
        - intercept_se: intercept SE (0 if constrained)
        - lambda_gc: genomic inflation factor
        - mean_chisq: mean chi-squared statistic
        - coef: (n_annot,) regression coefficients
        - coef_se: (n_annot,) coefficient standard errors
        - delete_values: (n_blocks, n_annot) jackknife delete values

    Raises:
        ValueError: If n_blocks < 2.
    """
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be >= 2 for variance estimation, got {n_blocks}")

    n_snps, n_annot = ld_scores.shape
    N = jnp.mean(sample_sizes)

    # Two-step estimator: first fit intercept, then h2
    if two_step is not None:
        # First step: estimate intercept using SNPs below threshold
        mask = chisq.ravel() < two_step
        # Use mean of low-chisq SNPs as intercept estimate
        intercept_est = jnp.where(
            jnp.sum(mask) > 0,
            jnp.mean(chisq.ravel()[mask]),
            1.0
        )
        intercept = float(intercept_est)

    # Determine whether to estimate or constrain intercept
    estimate_intercept = intercept is None

    # Build design matrix
    if estimate_intercept:
        # Include intercept column
        x = jnp.hstack([ld_scores, jnp.ones((n_snps, 1))])
        y = chisq
    else:
        # Subtract constrained intercept from response
        x = ld_scores
        y = chisq - intercept

    # Weight regression weights by sample size (LDSC convention)
    weighted_weights = weights * sample_sizes

    # Run IRWLS regression
    irwls_result = irwls(
        x=x,
        y=y,
        weights=weighted_weights,
        n_blocks=n_blocks,
        max_iter=2,
        slow=False,
    )

    # Extract coefficients and SEs
    if estimate_intercept:
        # Last coefficient is intercept
        coef = irwls_result.coef[:-1]
        intercept_val: float | Array = irwls_result.coef[-1]
        coef_se = irwls_result.se[:-1]
        intercept_se: float | Array = irwls_result.se[-1]
        delete_values = irwls_result.delete_values[:, :-1]
    else:
        coef = irwls_result.coef
        intercept_val = intercept  # type: ignore[assignment]
        coef_se = irwls_result.se
        intercept_se = 0.0
        delete_values = irwls_result.delete_values

    # Compute h2 from coefficients
    # h2 = sum_i (coef_i * M_i) / N
    h2 = jnp.sum(coef * m_annot.ravel()) / N

    # Compute h2 SE using delete values
    # h2_delete_k = sum_i (coef_delete_k_i * M_i) / N
    h2_delete = jnp.sum(delete_values * m_annot, axis=1) / N

    # Jackknife SE computation
    h2_pseudo = n_blocks * h2 - (n_blocks - 1) * h2_delete
    h2_pseudo_mean = jnp.mean(h2_pseudo)
    h2_pseudo_var = jnp.sum((h2_pseudo - h2_pseudo_mean) ** 2) / (n_blocks - 1)
    h2_se = jnp.sqrt(h2_pseudo_var) / jnp.sqrt(n_blocks)

    # Summary statistics
    mean_chisq = jnp.mean(chisq)
    # Lambda GC: median chi-squared / expected median under null (chi2_1)
    # Median of chi-squared(1) is 0.4549364
    lambda_gc = jnp.median(chisq) / 0.4549364

    return HsqResult(
        h2=float(h2),
        h2_se=float(h2_se),
        intercept=float(intercept_val),
        intercept_se=float(intercept_se),
        lambda_gc=float(lambda_gc),
        mean_chisq=float(mean_chisq),
        coef=coef,
        coef_se=coef_se,
        delete_values=delete_values,
    )


def estimate_gencov(
    z1: Array,
    z2: Array,
    ld_scores: Array,
    w1: Array,
    w2: Array,
    n1: Array,
    n2: Array,
    m_annot: Array,
    n_blocks: int = 200,
    intercept: float | None = None,
) -> GencovResult:
    """Estimate genetic covariance from bivariate summary statistics.

    Regresses z1 * z2 on LD scores to estimate genetic covariance between
    two traits. The model is:

        E[z1 * z2] = sqrt(N1 * N2) * gencov / M * ld + intercept

    where:
    - z1, z2: Z-scores from GWAS for traits 1 and 2
    - N1, N2: sample sizes
    - gencov: genetic covariance (to be estimated)
    - M: total number of SNPs
    - intercept: captures sample overlap between studies

    Args:
        z1: (n_snps, 1) Z-scores for trait 1.
        z2: (n_snps, 1) Z-scores for trait 2.
        ld_scores: (n_snps, n_annot) LD scores for each SNP and annotation.
        w1: (n_snps, 1) heritability weights for trait 1.
        w2: (n_snps, 1) heritability weights for trait 2.
        n1: (n_snps, 1) sample sizes for trait 1.
        n2: (n_snps, 1) sample sizes for trait 2.
        m_annot: (1, n_annot) number of SNPs per annotation.
        n_blocks: Number of jackknife blocks for SE estimation. Default 200.
        intercept: If None, estimate intercept. If float, constrain intercept
            to that value (e.g., intercept=0.0 for no sample overlap).

    Returns:
        GencovResult with:
        - gencov: genetic covariance estimate
        - gencov_se: standard error of gencov
        - intercept: intercept estimate (or constrained value)
        - intercept_se: intercept SE (0 if constrained)

    Raises:
        ValueError: If n_blocks < 2.
    """
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be >= 2 for variance estimation, got {n_blocks}")

    n_snps, n_annot = ld_scores.shape

    # Compute cross-trait product as response variable
    y = z1 * z2  # (n_snps, 1)

    # Mean sample sizes (geometric mean for cross-trait)
    N = jnp.sqrt(jnp.mean(n1) * jnp.mean(n2))

    # Determine whether to estimate or constrain intercept
    estimate_intercept = intercept is None

    # Build design matrix
    if estimate_intercept:
        x = jnp.hstack([ld_scores, jnp.ones((n_snps, 1))])
    else:
        x = ld_scores
        y = y - intercept

    # Compute weights as geometric mean of h2 weights
    weights = jnp.sqrt(w1 * w2)

    # Weight by sqrt(n1 * n2) for proper scaling
    weighted_weights = weights * jnp.sqrt(n1 * n2)

    # Run IRWLS regression
    irwls_result = irwls(
        x=x,
        y=y,
        weights=weighted_weights,
        n_blocks=n_blocks,
        max_iter=2,
        slow=False,
    )

    # Extract coefficients and SEs
    if estimate_intercept:
        coef = irwls_result.coef[:-1]
        intercept_val: float | Array = irwls_result.coef[-1]
        coef_se = irwls_result.se[:-1]
        intercept_se: float | Array = irwls_result.se[-1]
        delete_values = irwls_result.delete_values[:, :-1]
    else:
        coef = irwls_result.coef
        intercept_val = intercept  # type: ignore[assignment]
        coef_se = irwls_result.se
        intercept_se = 0.0
        delete_values = irwls_result.delete_values

    # Compute gencov from coefficients
    # gencov = sum_i (coef_i * M_i) / N
    gencov = jnp.sum(coef * m_annot.ravel()) / N

    # Compute gencov SE using delete values
    gencov_delete = jnp.sum(delete_values * m_annot, axis=1) / N

    # Jackknife SE computation
    gencov_pseudo = n_blocks * gencov - (n_blocks - 1) * gencov_delete
    gencov_pseudo_mean = jnp.mean(gencov_pseudo)
    gencov_pseudo_var = jnp.sum((gencov_pseudo - gencov_pseudo_mean) ** 2) / (n_blocks - 1)
    gencov_se = jnp.sqrt(gencov_pseudo_var) / jnp.sqrt(n_blocks)

    return GencovResult(
        gencov=float(gencov),
        gencov_se=float(gencov_se),
        intercept=float(intercept_val),
        intercept_se=float(intercept_se),
    )


def estimate_rg(
    z1: Array,
    z2: Array,
    ld_scores: Array,
    n1: Array,
    n2: Array,
    m_annot: Array,
    n_blocks: int = 200,
    intercept_h2: float | None = None,
    intercept_gencov: float | None = None,
    two_step: float | None = None,
) -> RGResult:
    """Estimate genetic correlation between two traits.

    Computes genetic correlation using bivariate LD score regression:

        rg = gencov / sqrt(h2_1 * h2_2)

    Steps:
    1. Convert z-scores to chi-squared for h2 estimation
    2. Estimate h2 for trait 1
    3. Estimate h2 for trait 2
    4. Estimate genetic covariance
    5. Compute rg with SE via ratio jackknife

    Args:
        z1: (n_snps, 1) Z-scores for trait 1.
        z2: (n_snps, 1) Z-scores for trait 2.
        ld_scores: (n_snps, n_annot) LD scores for each SNP and annotation.
        n1: (n_snps, 1) sample sizes for trait 1.
        n2: (n_snps, 1) sample sizes for trait 2.
        m_annot: (1, n_annot) number of SNPs per annotation.
        n_blocks: Number of jackknife blocks for SE estimation. Default 200.
        intercept_h2: If None, estimate h2 intercepts. If float, constrain
            h2 intercepts to that value.
        intercept_gencov: If None, estimate gencov intercept. If float,
            constrain gencov intercept to that value.
        two_step: If not None, use two-step estimator for h2 estimation.
            SNPs with chi-squared < two_step are used to estimate intercept
            first. Typical value is 30.

    Returns:
        RGResult with:
        - rg: genetic correlation estimate
        - rg_se: standard error of rg
        - z: z-score for testing rg != 0
        - p: two-sided p-value
        - hsq1: HsqResult for trait 1
        - hsq2: HsqResult for trait 2
        - gencov: GencovResult

    Raises:
        ValueError: If n_blocks < 2.
    """
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be >= 2 for variance estimation, got {n_blocks}")

    # Compute chi-squared from z-scores
    chisq1 = z1 ** 2
    chisq2 = z2 ** 2

    # Compute h2 weights for each trait
    w1 = hsq_weights(ld_scores, n1, m_annot)
    w2 = hsq_weights(ld_scores, n2, m_annot)

    # Estimate h2 for trait 1
    hsq1 = estimate_h2(
        chisq=chisq1,
        ld_scores=ld_scores,
        weights=w1,
        sample_sizes=n1,
        m_annot=m_annot,
        n_blocks=n_blocks,
        intercept=intercept_h2,
        two_step=two_step,
    )

    # Estimate h2 for trait 2
    hsq2 = estimate_h2(
        chisq=chisq2,
        ld_scores=ld_scores,
        weights=w2,
        sample_sizes=n2,
        m_annot=m_annot,
        n_blocks=n_blocks,
        intercept=intercept_h2,
        two_step=two_step,
    )

    # Estimate genetic covariance
    gencov_result = estimate_gencov(
        z1=z1,
        z2=z2,
        ld_scores=ld_scores,
        w1=w1,
        w2=w2,
        n1=n1,
        n2=n2,
        m_annot=m_annot,
        n_blocks=n_blocks,
        intercept=intercept_gencov,
    )

    # Compute rg = gencov / sqrt(h2_1 * h2_2)
    h2_1 = hsq1.h2
    h2_2 = hsq2.h2
    gencov = gencov_result.gencov

    # Mean sample sizes
    N1 = jnp.mean(n1)
    N2 = jnp.mean(n2)
    N_cross = jnp.sqrt(N1 * N2)

    # Handle case where h2 is negative or zero
    h2_prod = h2_1 * h2_2
    denom = jnp.sqrt(jnp.abs(h2_prod))

    # Compute rg
    rg = jnp.where(
        denom > 1e-10,
        gencov / denom,
        jnp.nan
    )

    # Set rg to nan if h2 product is negative
    rg = jnp.where(h2_prod >= 0, rg, jnp.nan)

    # Compute SE via ratio jackknife
    # Get delete values for h2_1, h2_2, and gencov
    h2_1_delete = jnp.sum(hsq1.delete_values * m_annot, axis=1) / N1
    h2_2_delete = jnp.sum(hsq2.delete_values * m_annot, axis=1) / N2

    # For gencov, we need to recompute delete values
    # Run IRWLS to get gencov delete values
    n_snps = z1.shape[0]
    y_gencov = z1 * z2

    estimate_intercept_gencov = intercept_gencov is None
    if estimate_intercept_gencov:
        x_gencov = jnp.hstack([ld_scores, jnp.ones((n_snps, 1))])
    else:
        x_gencov = ld_scores
        y_gencov = y_gencov - intercept_gencov

    weights_gencov = jnp.sqrt(w1 * w2) * jnp.sqrt(n1 * n2)

    irwls_gencov = irwls(
        x=x_gencov,
        y=y_gencov,
        weights=weights_gencov,
        n_blocks=n_blocks,
        max_iter=2,
        slow=False,
    )

    if estimate_intercept_gencov:
        gencov_delete_values = irwls_gencov.delete_values[:, :-1]
    else:
        gencov_delete_values = irwls_gencov.delete_values

    gencov_delete = jnp.sum(gencov_delete_values * m_annot, axis=1) / N_cross

    # Compute rg for each jackknife block
    denom_delete = jnp.sqrt(jnp.abs(h2_1_delete * h2_2_delete))
    # Floor denominator to avoid division by zero
    denom_delete = jnp.maximum(denom_delete, 1e-10)
    rg_delete = gencov_delete / denom_delete

    # Jackknife SE
    rg_pseudo = n_blocks * rg - (n_blocks - 1) * rg_delete
    rg_pseudo_mean = jnp.mean(rg_pseudo)
    rg_pseudo_var = jnp.sum((rg_pseudo - rg_pseudo_mean) ** 2) / (n_blocks - 1)
    rg_se = jnp.sqrt(rg_pseudo_var) / jnp.sqrt(n_blocks)

    # Z-score and p-value
    z_score = jnp.where(rg_se > 1e-10, rg / rg_se, 0.0)
    # Two-sided p-value: p = 2 * (1 - Phi(|z|))
    p_value = 2 * (1 - jax_stats.norm.cdf(jnp.abs(z_score)))

    return RGResult(
        rg=float(rg),
        rg_se=float(rg_se),
        z=float(z_score),
        p=float(p_value),
        hsq1=hsq1,
        hsq2=hsq2,
        gencov=gencov_result,
    )
