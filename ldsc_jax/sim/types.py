"""Type definitions for simulation utilities in ldsc_jax.

This module defines the data structures used by simulation functions
for generating synthetic GWAS summary statistics.
"""

from typing import NamedTuple

from jax import Array


class SimulatedH2Data(NamedTuple):
    """Container for simulated heritability data.

    This structure contains all inputs needed for the estimate_h2 function,
    along with the true parameter values used in the simulation for validation.

    Attributes:
        chisq: (n_snps, 1) chi-squared statistics from simulated GWAS.
        ld_scores: (n_snps, 1) LD scores for each SNP.
        sample_sizes: (n_snps, 1) sample sizes (constant across SNPs).
        weights: (n_snps, 1) regression weights computed from LD scores.
        m_annot: (1, 1) number of SNPs (total annotation count).
        true_h2: True heritability value used in simulation.
        true_intercept: True intercept value used in simulation.
    """

    chisq: Array  # (n_snps, 1) chi-squared statistics
    ld_scores: Array  # (n_snps, 1) LD scores
    sample_sizes: Array  # (n_snps, 1) sample sizes (constant)
    weights: Array  # (n_snps, 1) regression weights
    m_annot: Array  # (1, 1) number of SNPs
    true_h2: float  # True heritability used in simulation
    true_intercept: float  # True intercept used in simulation


class SimulatedRGData(NamedTuple):
    """Container for simulated genetic correlation data.

    This structure contains all inputs needed for the estimate_rg function,
    along with the true parameter values used in the simulation for validation.

    The bivariate LDSC model relates cross-trait Z-score covariance to genetic
    correlation: E[Z1 * Z2] = sqrt(N1 * N2) * rg * sqrt(h2_1 * h2_2) * l / M

    Attributes:
        z1: (n_snps, 1) Z-scores for trait 1.
        z2: (n_snps, 1) Z-scores for trait 2.
        ld_scores: (n_snps, 1) LD scores for each SNP.
        n1: (n_snps, 1) sample sizes for trait 1 (constant across SNPs).
        n2: (n_snps, 1) sample sizes for trait 2 (constant across SNPs).
        weights: (n_snps, 1) regression weights for bivariate regression.
        m_annot: (1, 1) number of SNPs (total annotation count).
        true_h2_1: True heritability for trait 1 used in simulation.
        true_h2_2: True heritability for trait 2 used in simulation.
        true_rg: True genetic correlation used in simulation.
        true_intercept: True intercept value used in simulation.
    """

    z1: Array  # (n_snps, 1) Z-scores trait 1
    z2: Array  # (n_snps, 1) Z-scores trait 2
    ld_scores: Array  # (n_snps, 1) LD scores
    n1: Array  # (n_snps, 1) sample sizes trait 1
    n2: Array  # (n_snps, 1) sample sizes trait 2
    weights: Array  # (n_snps, 1) regression weights
    m_annot: Array  # (1, 1) number of SNPs
    true_h2_1: float  # True heritability trait 1
    true_h2_2: float  # True heritability trait 2
    true_rg: float  # True genetic correlation
    true_intercept: float  # True intercept
