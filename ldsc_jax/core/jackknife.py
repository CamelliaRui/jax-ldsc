"""Block jackknife estimation for linear regression coefficients.

This module implements block jackknife standard error estimation,
which is used in LD Score Regression for estimating standard errors
of regression coefficients.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ldsc_jax.core.types import JackknifeResult


def block_jackknife(
    x: Array,
    y: Array,
    n_blocks: int,
    separators: Array | None = None,
) -> JackknifeResult:
    """Block jackknife for linear regression coefficients.

    Computes OLS coefficients and their standard errors using block jackknife.
    The algorithm:
    1. Divides data into n_blocks contiguous blocks
    2. For each block k, computes leave-one-block-out estimate (delete value)
    3. Estimates SE using pseudo-values

    Args:
        x: Predictor matrix with shape (n_obs, n_features).
        y: Response vector with shape (n_obs, 1).
        n_blocks: Number of jackknife blocks. Must be >= 2 for variance estimation.
        separators: Optional array of block separators with shape (n_blocks + 1,).
            If None, blocks are created with equal sizes.

    Returns:
        JackknifeResult with:
        - estimate: (n_features,) OLS coefficients
        - se: (n_features,) jackknife standard errors
        - delete_values: (n_blocks, n_features) leave-one-block-out estimates

    Raises:
        ValueError: If n_blocks < 2.
    """
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be >= 2 for variance estimation, got {n_blocks}")

    n_obs = x.shape[0]

    # Compute block separators if not provided
    if separators is None:
        block_size = n_obs // n_blocks
        separators = jnp.array([k * block_size for k in range(n_blocks + 1)])
        # Last separator should be n_obs to include all observations
        separators = separators.at[-1].set(n_obs)

    # Flatten y to 1D for consistent handling
    y_flat = y.ravel()

    # Compute full OLS estimate via normal equations: beta = (X'X)^(-1) X'y
    xtx = x.T @ x
    xty = x.T @ y_flat
    estimate = jnp.linalg.solve(xtx, xty)

    # Compute delete-k estimates for each block
    delete_values_list = []
    for k in range(n_blocks):
        start = separators[k]
        end = separators[k + 1]

        # Create mask for leave-one-block-out
        # Include observations before start and after end
        mask_before = jnp.arange(n_obs) < start
        mask_after = jnp.arange(n_obs) >= end
        mask = mask_before | mask_after

        # Extract leave-one-block-out data
        x_k = x[mask]
        y_k = y_flat[mask]

        # Compute delete-k estimate
        xtx_k = x_k.T @ x_k
        xty_k = x_k.T @ y_k
        delete_k = jnp.linalg.solve(xtx_k, xty_k)
        delete_values_list.append(delete_k)

    delete_values = jnp.stack(delete_values_list, axis=0)

    # Compute jackknife SE using pseudo-values
    # pseudo_k = n_blocks * estimate - (n_blocks - 1) * delete_k
    pseudo_values = n_blocks * estimate - (n_blocks - 1) * delete_values

    # SE = std(pseudo_values, ddof=1) / sqrt(n_blocks)
    # Using ddof=1 for unbiased sample standard deviation
    pseudo_mean = jnp.mean(pseudo_values, axis=0)
    pseudo_var = jnp.sum((pseudo_values - pseudo_mean) ** 2, axis=0) / (n_blocks - 1)
    se = jnp.sqrt(pseudo_var) / jnp.sqrt(n_blocks)

    return JackknifeResult(
        estimate=estimate,
        se=se,
        delete_values=delete_values,
    )


def ratio_jackknife(
    est: Array,
    numer_delete_values: Array,
    denom_delete_values: Array,
) -> JackknifeResult:
    """Jackknife standard errors for ratio of two estimates.

    Computes SE for est = numer / denom using delete values from
    both numerator and denominator jackknife.

    This is used in LDSC when estimating h² (ratio of coefficient to M/N).

    Algorithm:
        1. Compute ratio delete values: ratio_delete = numer_delete / denom_delete
        2. Compute pseudo-values: pseudo = n_blocks * est - (n_blocks - 1) * ratio_delete
        3. SE = std(pseudo, ddof=1) / sqrt(n_blocks)

    Args:
        est: Point estimate of the ratio, shape () or (n_params,).
        numer_delete_values: Delete values for numerator, shape (n_blocks,)
            or (n_blocks, n_params). Must have n_blocks >= 2.
        denom_delete_values: Delete values for denominator, shape (n_blocks,)
            or (n_blocks, n_params).

    Returns:
        JackknifeResult with:
        - estimate: the input ratio estimate
        - se: jackknife SE for the ratio
        - delete_values: (n_blocks,) or (n_blocks, n_params) ratio delete values

    Raises:
        ValueError: If n_blocks < 2 (inferred from numer_delete_values.shape[0]).
    """
    # Get number of blocks from first dimension of delete values
    n_blocks = numer_delete_values.shape[0]
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be >= 2 for variance estimation, got {n_blocks}")

    # Compute ratio delete values
    ratio_delete_values = numer_delete_values / denom_delete_values

    # Compute pseudo-values
    # pseudo_k = n_blocks * est - (n_blocks - 1) * ratio_delete_k
    pseudo_values = n_blocks * est - (n_blocks - 1) * ratio_delete_values

    # Compute jackknife SE
    # SE = std(pseudo_values, ddof=1) / sqrt(n_blocks)
    # Using ddof=1 for unbiased sample standard deviation
    pseudo_mean = jnp.mean(pseudo_values, axis=0)
    pseudo_var = jnp.sum((pseudo_values - pseudo_mean) ** 2, axis=0) / (n_blocks - 1)
    se = jnp.sqrt(pseudo_var) / jnp.sqrt(n_blocks)

    return JackknifeResult(
        estimate=est,
        se=se,
        delete_values=ratio_delete_values,
    )
