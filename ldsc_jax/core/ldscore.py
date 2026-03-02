"""LD Score computation for LDSC regression.

This module implements the computation of LD scores from normalized genotype data.
LD scores measure linkage disequilibrium around each SNP and are the primary
inputs to LD Score Regression analysis.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


def _compute_correlation(geno_j: Array, geno_k: Array) -> Array:
    """Compute Pearson correlation between two genotype vectors.

    Args:
        geno_j: Genotype values for SNP j, shape (n_indiv,).
        geno_k: Genotype values for SNP k, shape (n_indiv,) or (n_indiv, m).

    Returns:
        Correlation coefficient(s), scalar or shape (m,).
    """
    # Mean-center the vectors
    geno_j_centered = geno_j - jnp.mean(geno_j)

    if geno_k.ndim == 1:
        geno_k_centered = geno_k - jnp.mean(geno_k)
        # Compute correlation: r = cov(j, k) / (std(j) * std(k))
        numerator = jnp.sum(geno_j_centered * geno_k_centered)
        denominator = jnp.sqrt(
            jnp.sum(geno_j_centered**2) * jnp.sum(geno_k_centered**2)
        )
        # Guard against division by zero when either SNP has zero variance
        return jnp.where(denominator > 0, numerator / denominator, 0.0)
    else:
        # Vectorized for multiple SNPs: geno_k is (n_indiv, m)
        geno_k_centered = geno_k - jnp.mean(geno_k, axis=0, keepdims=True)
        # Compute correlation for each column
        numerator = jnp.sum(
            geno_j_centered[:, None] * geno_k_centered, axis=0
        )  # (m,)
        std_j = jnp.sqrt(jnp.sum(geno_j_centered**2))
        std_k = jnp.sqrt(jnp.sum(geno_k_centered**2, axis=0))  # (m,)
        denominator = std_j * std_k
        # Guard against division by zero when either SNP has zero variance
        return jnp.where(denominator > 0, numerator / denominator, 0.0)


def compute_ld_scores(
    genotypes: Array,
    block_left: Array,
    chunk_size: int = 50,
    annot: Array | None = None,
) -> Array:
    """Compute LD scores from normalized genotype data.

    For each SNP j, computes:
        l_j = sum_{k in window} r^2_{jk}

    where the window is defined by block_left[j] to j (inclusive).

    When annotations are provided, computes partitioned LD scores:
        l_{ja} = sum_{k in window} r^2_{jk} * annot[k, a]

    The correlation r is the Pearson correlation coefficient:
        r = cov(X_j, X_k) / (std(X_j) * std(X_k))

    Args:
        genotypes: Normalized genotype matrix with shape (n_indiv, n_snps).
            Should be mean-centered and variance-scaled so that
            cov(X_j, X_k) = cor(X_j, X_k).
        block_left: For each SNP, index of leftmost SNP in its LD window.
            Shape (n_snps,). Window for SNP j includes SNPs from block_left[j]
            to j (inclusive).
        chunk_size: Number of SNPs to compute simultaneously for memory
            efficiency. Larger values use more memory but may be faster.
        annot: Optional annotation matrix with shape (n_snps, n_annot) for
            partitioned heritability analysis. If None, computes basic LD scores.

    Returns:
        LD scores with shape (n_snps,) if no annotations, or (n_snps, n_annot)
        if annotations are provided.

    Example:
        >>> import jax.numpy as jnp
        >>> # Normalized genotypes for 100 individuals, 20 SNPs
        >>> genotypes = jnp.array(np.random.randn(100, 20))
        >>> # Window of 5 SNPs to the left
        >>> block_left = jnp.array([max(0, j - 5) for j in range(20)])
        >>> ld_scores = compute_ld_scores(genotypes, block_left)
        >>> ld_scores.shape
        (20,)
    """
    n_indiv, n_snps = genotypes.shape

    # Determine output shape based on annotations
    if annot is not None:
        n_annot = annot.shape[1]
        ld_scores = jnp.zeros((n_snps, n_annot))
    else:
        ld_scores = jnp.zeros(n_snps)

    # Process SNPs in chunks for memory efficiency
    for chunk_start in range(0, n_snps, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_snps)

        # Compute LD scores for this chunk of SNPs
        for j in range(chunk_start, chunk_end):
            left = int(block_left[j])

            # Extract genotypes for current SNP and its window
            geno_j = genotypes[:, j]  # (n_indiv,)
            geno_window = genotypes[:, left : j + 1]  # (n_indiv, window_size)

            # Compute Pearson correlations with all SNPs in window
            r_values = _compute_correlation(geno_j, geno_window)  # (window_size,)

            # Compute r^2 values
            r_sq_values = r_values**2  # (window_size,)

            if annot is not None:
                # Partitioned LD scores: weight by annotations
                # l_{ja} = sum_k r^2_{jk} * annot[k, a]
                annot_window = annot[left : j + 1, :]  # (window_size, n_annot)
                ld_scores = ld_scores.at[j, :].set(
                    jnp.sum(r_sq_values[:, None] * annot_window, axis=0)
                )
            else:
                # Basic LD score: sum of r^2 values
                ld_scores = ld_scores.at[j].set(jnp.sum(r_sq_values))

    return ld_scores
