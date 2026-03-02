"""Core NamedTuple result types for ldsc_jax.

This module defines the primary data structures used throughout ldsc_jax
for representing results from LD Score Regression analyses.
"""

from typing import NamedTuple

from jax import Array


class JackknifeResult(NamedTuple):
    """Result from block jackknife estimation.

    Attributes:
        estimate: Point estimates with shape (n_params,).
        se: Standard errors with shape (n_params,).
        delete_values: Delete-one estimates with shape (n_blocks, n_params).
    """

    estimate: Array  # (n_params,) point estimates
    se: Array  # (n_params,) standard errors
    delete_values: Array  # (n_blocks, n_params)


class GencovResult(NamedTuple):
    """Result from genetic covariance estimation.

    Attributes:
        gencov: Genetic covariance estimate.
        gencov_se: Standard error of genetic covariance.
        intercept: Intercept estimate.
        intercept_se: Standard error of intercept.
    """

    gencov: float  # Genetic covariance estimate
    gencov_se: float  # Standard error
    intercept: float  # Intercept estimate
    intercept_se: float  # Intercept SE


class HsqResult(NamedTuple):
    """Result from heritability (h2) estimation.

    Attributes:
        h2: Heritability estimate.
        h2_se: Standard error of heritability.
        intercept: Intercept estimate (captures confounding).
        intercept_se: Standard error of intercept.
        lambda_gc: Genomic inflation factor (lambda GC).
        mean_chisq: Mean chi-squared statistic.
        coef: Coefficient estimates with shape (n_annot,).
        coef_se: Coefficient standard errors with shape (n_annot,).
        delete_values: Jackknife delete-one values with shape (n_blocks, n_annot).
    """

    h2: float  # Heritability estimate
    h2_se: float  # Standard error
    intercept: float  # Intercept estimate
    intercept_se: float  # Intercept SE
    lambda_gc: float  # Lambda GC
    mean_chisq: float  # Mean chi-squared
    coef: Array  # (n_annot,) coefficients
    coef_se: Array  # (n_annot,) coefficient SEs
    delete_values: Array  # (n_blocks, n_annot)


class RGResult(NamedTuple):
    """Result from genetic correlation (rg) estimation.

    Attributes:
        rg: Genetic correlation estimate.
        rg_se: Standard error of genetic correlation.
        z: Z-score for testing rg != 0.
        p: P-value for testing rg != 0.
        hsq1: Heritability result for trait 1.
        hsq2: Heritability result for trait 2.
        gencov: Genetic covariance result.
    """

    rg: float  # Genetic correlation
    rg_se: float  # Standard error
    z: float  # Z-score
    p: float  # P-value
    hsq1: HsqResult  # Trait 1 heritability
    hsq2: HsqResult  # Trait 2 heritability
    gencov: GencovResult  # Genetic covariance


class IRWLSResult(NamedTuple):
    """Result from Iteratively Reweighted Least Squares regression.

    IRWLS is used in LDSC regression to downweight high-leverage points
    and outliers, producing more robust coefficient estimates.

    Attributes:
        coef: Regression coefficients with shape (n_features,).
        se: Standard errors from jackknife with shape (n_features,).
        delete_values: Jackknife delete-one estimates with shape (n_blocks, n_features).
        weights: Final observation weights with shape (n_obs,).
    """

    coef: Array  # (n_features,) final coefficients
    se: Array  # (n_features,) standard errors from jackknife
    delete_values: Array  # (n_blocks, n_features) jackknife delete values
    weights: Array  # (n_obs,) final weights
